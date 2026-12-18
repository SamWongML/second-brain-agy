//! Lock-free in-memory heterogeneous CSR graph (`ArcSwap<GraphSnapshot { frozen_csr, delta }>`)
//! with monotonic never-reused `NodeId`s, `<0.1 ms` live delta swaps, background compaction,
//! precomputed `frozen_degrees` & `hub_norm_table` (ZERO per-query O(N) allocations),
//! Andersen-Chung-Lang sparse local push-PPR (`alpha = 0.15`, `epsilon = 1e-4`),
//! pre-PPR bi-temporal masking (`valid_until < as_of`), and O(log E) ANN k-NN synonymy discovery.

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use arc_swap::ArcSwap;
use kb_core::{DocStatus, KbResult, PrivacyLevel, RelationPredicate};
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

use crate::search_trait::{IndexClaimRecord, SearchIndex};

pub type NodeId = u32;

/// Default hard cap on nodes returned by `GraphSnapshot::expand_hops`.
pub const DEFAULT_EXPAND_MAX_NODES: usize = 64;

/// Default hard cap on edges returned by `GraphSnapshot::expand_hops`.
pub const DEFAULT_EXPAND_MAX_EDGES: usize = 128;

/// Default teleportation damping factor for sparse local push-PPR.
pub const DEFAULT_PPR_ALPHA: f32 = 0.15;

/// Default residual tolerance for Andersen-Chung-Lang local push-PPR (`O(1 / (alpha * epsilon))`).
pub const DEFAULT_PPR_EPSILON: f32 = 1e-4;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Document,
    Chunk,
    Entity,
    BipartiteClaim,
}

impl NodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Chunk => "chunk",
            Self::Entity => "entity",
            Self::BipartiteClaim => "bipartite_claim",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "chunk" => Self::Chunk,
            "entity" => Self::Entity,
            "bipartite_claim" => Self::BipartiteClaim,
            _ => Self::Document,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Wikilink,
    MarkdownLink,
    Supersedes,
    DependsOn,
    Cites,
    PostmortemOf,
    ImplementsPolicy,
    Contradicts,
    GitCochange,
    Synonymy,
    ClaimRole,
    ClaimEvidence,
    ExtractedClaim,
    DocChunk,
}

impl EdgeKind {
    /// The 9 deterministic link edge kinds exposed by §2.6 `kb_traverse(edge_types=...)`.
    pub const TRAVERSE_KINDS: &'static [Self] = &[
        Self::Wikilink,
        Self::MarkdownLink,
        Self::Supersedes,
        Self::DependsOn,
        Self::Cites,
        Self::PostmortemOf,
        Self::ImplementsPolicy,
        Self::Contradicts,
        Self::GitCochange,
    ];

    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wikilink => "wikilink",
            Self::MarkdownLink => "markdown_link",
            Self::Supersedes => "supersedes",
            Self::DependsOn => "depends_on",
            Self::Cites => "cites",
            Self::PostmortemOf => "postmortem_of",
            Self::ImplementsPolicy => "implements_policy",
            Self::Contradicts => "contradicts",
            Self::GitCochange => "git_cochange",
            Self::Synonymy => "synonymy",
            Self::ClaimRole => "claim_role",
            Self::ClaimEvidence => "claim_evidence",
            Self::ExtractedClaim => "extracted_claim",
            Self::DocChunk => "doc_chunk",
        }
    }

    /// Strictly parse any known [`EdgeKind`] string (returns `None` for unrecognized values).
    pub fn parse_strict(s: &str) -> Option<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "wikilink" => Some(Self::Wikilink),
            "markdown_link" => Some(Self::MarkdownLink),
            "supersedes" => Some(Self::Supersedes),
            "depends_on" => Some(Self::DependsOn),
            "cites" => Some(Self::Cites),
            "postmortem_of" => Some(Self::PostmortemOf),
            "implements_policy" => Some(Self::ImplementsPolicy),
            "contradicts" => Some(Self::Contradicts),
            "git_cochange" => Some(Self::GitCochange),
            "synonymy" => Some(Self::Synonymy),
            "claim_role" => Some(Self::ClaimRole),
            "claim_evidence" => Some(Self::ClaimEvidence),
            "extracted_claim" => Some(Self::ExtractedClaim),
            "doc_chunk" => Some(Self::DocChunk),
            _ => None,
        }
    }

    /// Strictly parse one of the 9 §2.6 `kb_traverse` `edge_types` values.
    pub fn parse_traverse(s: &str) -> Option<Self> {
        let parsed = Self::parse_strict(s)?;
        parsed.is_traverse_kind().then_some(parsed)
    }

    /// Returns `true` if this edge kind is part of the §2.6 `kb_traverse` deterministic link set.
    pub fn is_traverse_kind(&self) -> bool {
        matches!(
            self,
            Self::Wikilink
                | Self::MarkdownLink
                | Self::Supersedes
                | Self::DependsOn
                | Self::Cites
                | Self::PostmortemOf
                | Self::ImplementsPolicy
                | Self::Contradicts
                | Self::GitCochange
        )
    }

    pub fn parse(s: &str) -> Self {
        Self::parse_strict(s).unwrap_or(Self::Wikilink)
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct NodeMeta {
    pub id: NodeId,
    pub key: String,
    pub kind: NodeKind,
    pub label: String,
    pub path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct GraphEdgeInput {
    pub src_key: String,
    pub src_kind: NodeKind,
    pub src_label: String,
    pub src_path: Option<String>,
    pub dst_key: String,
    pub dst_kind: NodeKind,
    pub dst_label: String,
    pub dst_path: Option<String>,
    pub kind: EdgeKind,
    pub weight: f32,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub source_doc_path: Option<String>,
}

#[derive(Debug, Clone)]
pub struct CsrEdge {
    pub dst: NodeId,
    pub kind: EdgeKind,
    pub weight: f32,
    pub valid_from_epoch: Option<i64>,
    pub valid_until_epoch: Option<i64>,
    pub source_doc_path: Option<String>,
}

impl CsrEdge {
    #[inline]
    pub fn is_valid_at(&self, as_of_epoch: Option<i64>) -> bool {
        let Some(ts) = as_of_epoch else {
            return true;
        };
        if let Some(until) = self.valid_until_epoch
            && until < ts
        {
            return false;
        }
        if let Some(from) = self.valid_from_epoch
            && from > ts
        {
            return false;
        }
        true
    }
}

/// Immutable Compressed Sparse Row adjacency representation with precomputed degree and
/// hub-normalization tables (`1 / deg(v)^0.6`) so query-time push-PPR incurs ZERO O(N) allocations.
#[derive(Debug, Clone)]
pub struct FrozenCsr {
    pub node_count: usize,
    pub offsets: Vec<usize>,
    pub edges: Vec<CsrEdge>,
    pub rev_offsets: Vec<usize>,
    pub rev_edges: Vec<(NodeId, usize)>, // (src, edge_idx_in_edges)
    /// Precomputed total incident degree (`out + in`) for every node in `0..node_count`.
    pub frozen_degrees: Arc<[f32]>,
    /// Precomputed hub-normalization weight `1 / max(deg(v), 1)^0.6` for every node.
    pub hub_norm_table: Arc<[f32]>,
    /// Per-document edge index for O(doc_edges) tombstoning on live `apply_doc_delta`.
    pub doc_edge_index: HashMap<String, Vec<(NodeId, usize)>>,
}

impl Default for FrozenCsr {
    fn default() -> Self {
        Self {
            node_count: 0,
            offsets: Vec::new(),
            edges: Vec::new(),
            rev_offsets: Vec::new(),
            rev_edges: Vec::new(),
            frozen_degrees: Arc::from([]),
            hub_norm_table: Arc::from([]),
            doc_edge_index: HashMap::new(),
        }
    }
}

impl FrozenCsr {
    pub fn build(node_count: usize, mut raw: Vec<(NodeId, CsrEdge)>) -> Self {
        raw.sort_by_key(|(src, _)| *src);
        let mut counts = vec![0usize; node_count];
        let mut rev_counts = vec![0usize; node_count];
        for (src, e) in &raw {
            if (*src as usize) < node_count && (e.dst as usize) < node_count {
                counts[*src as usize] += 1;
                rev_counts[e.dst as usize] += 1;
            }
        }
        let mut offsets = vec![0usize; node_count + 1];
        for i in 0..node_count {
            offsets[i + 1] = offsets[i] + counts[i];
        }
        let mut rev_offsets = vec![0usize; node_count + 1];
        for i in 0..node_count {
            rev_offsets[i + 1] = rev_offsets[i] + rev_counts[i];
        }

        let mut edges = Vec::with_capacity(raw.len());
        for (src, e) in raw {
            if (src as usize) < node_count && (e.dst as usize) < node_count {
                edges.push(e);
            }
        }

        let mut rev_edges = vec![(0u32, 0usize); edges.len()];
        let mut rev_cursor = rev_offsets[..node_count].to_vec();
        let mut doc_edge_index: HashMap<String, Vec<(NodeId, usize)>> = HashMap::new();
        for src in 0..node_count {
            for (edge_idx, edge) in edges
                .iter()
                .enumerate()
                .take(offsets[src + 1])
                .skip(offsets[src])
            {
                let dst = edge.dst as usize;
                let pos = rev_cursor[dst];
                rev_edges[pos] = (src as NodeId, edge_idx);
                rev_cursor[dst] += 1;
                if let Some(ref doc_path) = edge.source_doc_path {
                    doc_edge_index
                        .entry(doc_path.clone())
                        .or_default()
                        .push((src as NodeId, edge_idx));
                }
            }
        }

        // Precompute degrees and hub normalization weights ONCE at snapshot build time.
        let mut deg_vec = Vec::with_capacity(node_count);
        let mut hub_vec = Vec::with_capacity(node_count);
        for i in 0..node_count {
            let total_deg = (counts[i] + rev_counts[i]) as f32;
            deg_vec.push(total_deg);
            hub_vec.push(hub_norm_from_degree(total_deg));
        }

        Self {
            node_count,
            offsets,
            edges,
            rev_offsets,
            rev_edges,
            frozen_degrees: Arc::from(deg_vec),
            hub_norm_table: Arc::from(hub_vec),
            doc_edge_index,
        }
    }

    #[inline]
    pub fn out_edges(&self, u: NodeId) -> (usize, &[CsrEdge]) {
        let idx = u as usize;
        if idx >= self.node_count {
            return (0, &[]);
        }
        let start = self.offsets[idx];
        let end = self.offsets[idx + 1];
        (start, &self.edges[start..end])
    }

    #[inline]
    pub fn in_edges(&self, u: NodeId) -> &[(NodeId, usize)] {
        let idx = u as usize;
        if idx >= self.node_count {
            return &[];
        }
        &self.rev_edges[self.rev_offsets[idx]..self.rev_offsets[idx + 1]]
    }

    #[inline]
    pub fn degree(&self, u: NodeId) -> f32 {
        self.frozen_degrees.get(u as usize).copied().unwrap_or(0.0)
    }

    #[inline]
    pub fn hub_norm(&self, u: NodeId) -> f32 {
        self.hub_norm_table.get(u as usize).copied().unwrap_or(1.0)
    }
}

#[inline]
fn hub_norm_from_degree(deg: f32) -> f32 {
    1.0 / deg.max(1.0).powf(0.6)
}

/// Lock-free live edit overlay swapped atomically on incremental updates.
#[derive(Debug, Clone, Default)]
pub struct DeltaOverlay {
    pub added_edges: Vec<(NodeId, CsrEdge)>,
    /// Tombstones referencing `(src, global_edge_idx_in_frozen_csr)`.
    pub tombstones: HashSet<(NodeId, usize)>,
}

impl DeltaOverlay {
    pub fn len(&self) -> usize {
        self.added_edges.len() + self.tombstones.len()
    }

    pub fn is_empty(&self) -> bool {
        self.added_edges.is_empty() && self.tombstones.is_empty()
    }
}

/// Telemetry returned by [`GraphSnapshot::sparse_push_ppr_with_stats`] to verify local complexity.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq, Serialize, Deserialize)]
pub struct PushPprStats {
    pub total_nodes: usize,
    pub nodes_touched: usize,
    pub pushes_executed: usize,
}

/// Point-in-time immutable snapshot read by concurrent query workers via `ArcSwap::load()`.
#[derive(Debug, Clone, Default)]
pub struct GraphSnapshot {
    pub frozen_csr: Arc<FrozenCsr>,
    pub delta: DeltaOverlay,
    pub nodes: Arc<Vec<NodeMeta>>,
    pub key_to_id: Arc<HashMap<String, NodeId>>,
}

impl GraphSnapshot {
    pub fn node_count(&self) -> usize {
        self.nodes.len()
    }

    pub fn total_live_edges(&self) -> usize {
        self.frozen_csr
            .edges
            .len()
            .saturating_sub(self.delta.tombstones.len())
            + self.delta.added_edges.len()
    }

    pub fn get_node_id(&self, key: &str) -> Option<NodeId> {
        self.key_to_id.get(key).copied()
    }

    /// Andersen-Chung-Lang sparse local push-PPR (`O(1 / (alpha * epsilon))`).
    ///
    /// - Uses precomputed `FrozenCsr::{frozen_degrees, hub_norm_table}` with **ZERO** per-query
    ///   `O(N)` allocations.
    /// - Masks bi-temporal edges (`valid_until < as_of` / `valid_from > as_of`) BEFORE computing
    ///   effective degrees and transition probabilities on visited nodes only.
    /// - Applies hub degree normalization (`1 / deg(v)^0.6`) and bidirectional propagation
    ///   (forward `1.0`, reverse `0.65`).
    pub fn sparse_push_ppr(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        epsilon: f32,
        top_k: usize,
    ) -> Vec<(NodeMeta, f32)> {
        self.sparse_push_ppr_with_stats(seeds, as_of_epoch, alpha, epsilon, top_k)
            .0
    }

    /// Sparse local push-PPR returning both ranked nodes and local work statistics.
    pub fn sparse_push_ppr_with_stats(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        epsilon: f32,
        top_k: usize,
    ) -> (Vec<(NodeMeta, f32)>, PushPprStats) {
        self.sparse_push_ppr_filtered_with_stats(
            seeds,
            as_of_epoch,
            alpha,
            epsilon,
            top_k,
            true,
            |_| true,
            |_| true,
        )
    }

    /// Sparse local push-PPR with live node & edge visibility predicates (e.g. `privacy_fence`).
    #[allow(clippy::too_many_arguments)]
    pub fn sparse_push_ppr_filtered<FN, FE>(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        epsilon: f32,
        top_k: usize,
        allow_node: FN,
        allow_edge: FE,
    ) -> Vec<(NodeMeta, f32)>
    where
        FN: Fn(&NodeMeta) -> bool,
        FE: Fn(&CsrEdge) -> bool,
    {
        self.sparse_push_ppr_filtered_with_stats(
            seeds,
            as_of_epoch,
            alpha,
            epsilon,
            top_k,
            false,
            allow_node,
            allow_edge,
        )
        .0
    }

    #[allow(clippy::too_many_arguments)]
    fn sparse_push_ppr_filtered_with_stats<FN, FE>(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        epsilon: f32,
        top_k: usize,
        unfiltered: bool,
        allow_node: FN,
        allow_edge: FE,
    ) -> (Vec<(NodeMeta, f32)>, PushPprStats)
    where
        FN: Fn(&NodeMeta) -> bool,
        FE: Fn(&CsrEdge) -> bool,
    {
        let n = self.nodes.len();
        let mut stats = PushPprStats {
            total_nodes: n,
            nodes_touched: 0,
            pushes_executed: 0,
        };
        if n == 0 || seeds.is_empty() || top_k == 0 {
            return (Vec::new(), stats);
        }

        let alpha = alpha.clamp(0.05, 0.95);
        let damp = 1.0 - alpha;
        let eps = epsilon.clamp(1e-7, 0.25);

        // Build sparse delta adjacency index ONLY for live delta edges (O(|delta|), independent of N).
        let has_tombstones = !self.delta.tombstones.is_empty();
        let has_delta = !self.delta.added_edges.is_empty();
        let mut delta_out: HashMap<NodeId, Vec<&CsrEdge>> = HashMap::new();
        let mut delta_in: HashMap<NodeId, Vec<(NodeId, &CsrEdge)>> = HashMap::new();
        if has_delta {
            for (src, edge) in &self.delta.added_edges {
                if edge.is_valid_at(as_of_epoch) && allow_edge(edge) {
                    delta_out.entry(*src).or_default().push(edge);
                    delta_in.entry(edge.dst).or_default().push((*src, edge));
                }
            }
        }

        // Fast path: when unfiltered, delta is empty, and no temporal filter is active, frozen_degrees
        // and hub_norm_table are exact O(1) lookups with zero recomputation!
        // When predicates, delta, or as_of are active, compute effective degree lazily ONLY for nodes
        // touched by the local neighborhood and memoize sparsely (ZERO O(N) allocations, ZERO private
        // degree side-channel).
        let exact_frozen_degrees =
            unfiltered && !has_tombstones && !has_delta && as_of_epoch.is_none();
        let mut deg_cache: HashMap<NodeId, (f32, f32)> = HashMap::new();

        let effective_deg_and_hub =
            |v: NodeId, cache: &mut HashMap<NodeId, (f32, f32)>| -> (f32, f32) {
                if exact_frozen_degrees && (v as usize) < self.frozen_csr.node_count {
                    return (
                        self.frozen_csr.degree(v).max(1.0),
                        self.frozen_csr.hub_norm(v),
                    );
                }
                if let Some(&cached) = cache.get(&v) {
                    return cached;
                }
                let mut deg = 0usize;
                let (base, out_slice) = self.frozen_csr.out_edges(v);
                for (off, e) in out_slice.iter().enumerate() {
                    if (!has_tombstones || !self.delta.tombstones.contains(&(v, base + off)))
                        && e.is_valid_at(as_of_epoch)
                        && (e.dst as usize) < n
                        && allow_edge(e)
                        && allow_node(&self.nodes[e.dst as usize])
                    {
                        deg += 1;
                    }
                }
                for &(src, g_idx) in self.frozen_csr.in_edges(v) {
                    if !has_tombstones || !self.delta.tombstones.contains(&(src, g_idx)) {
                        let e = &self.frozen_csr.edges[g_idx];
                        if e.is_valid_at(as_of_epoch)
                            && (src as usize) < n
                            && allow_edge(e)
                            && allow_node(&self.nodes[src as usize])
                        {
                            deg += 1;
                        }
                    }
                }
                if has_delta {
                    if let Some(added) = delta_out.get(&v) {
                        for e in added {
                            if (e.dst as usize) < n && allow_node(&self.nodes[e.dst as usize]) {
                                deg += 1;
                            }
                        }
                    }
                    if let Some(added_in) = delta_in.get(&v) {
                        for &(src, _) in added_in {
                            if (src as usize) < n && allow_node(&self.nodes[src as usize]) {
                                deg += 1;
                            }
                        }
                    }
                }
                let deg_f = (deg as f32).max(1.0);
                let pair = (deg_f, hub_norm_from_degree(deg_f));
                cache.insert(v, pair);
                pair
            };

        // Normalize personalization vector sparsely.
        let mut seed_weights: HashMap<NodeId, f32> = HashMap::with_capacity(seeds.len());
        let mut seed_sum = 0.0f32;
        for &(id, w) in seeds {
            if (id as usize) < n && w > 0.0 && allow_node(&self.nodes[id as usize]) {
                *seed_weights.entry(id).or_insert(0.0) += w;
                seed_sum += w;
            }
        }
        if seed_sum <= 1e-12 {
            return (Vec::new(), stats);
        }
        let norm_seeds: Vec<(NodeId, f32)> = seed_weights
            .into_iter()
            .map(|(id, w)| (id, w / seed_sum))
            .collect();

        let mut estimate: HashMap<NodeId, f32> = HashMap::with_capacity(64);
        let mut residual: HashMap<NodeId, f32> = HashMap::with_capacity(64);
        let mut queue: VecDeque<NodeId> = VecDeque::with_capacity(64);
        let mut in_queue: HashSet<NodeId> = HashSet::with_capacity(64);
        let mut touched: HashSet<NodeId> = HashSet::with_capacity(64);

        for &(id, w) in &norm_seeds {
            residual.insert(id, w);
            touched.insert(id);
            let (deg_u, _) = effective_deg_and_hub(id, &mut deg_cache);
            if w >= eps * deg_u && in_queue.insert(id) {
                queue.push_back(id);
            }
        }

        // Andersen-Chung-Lang local push loop bounded strictly by O(1 / (alpha * epsilon)).
        let max_pushes = ((12.0 / (alpha * eps)).round() as usize).clamp(1_000, 200_000);
        let mut neighbor_buf: Vec<(NodeId, f32)> = Vec::with_capacity(32);

        while let Some(u) = queue.pop_front() {
            in_queue.remove(&u);
            if stats.pushes_executed >= max_pushes {
                break;
            }
            let r_u = residual.get(&u).copied().unwrap_or(0.0);
            let (deg_u, _) = effective_deg_and_hub(u, &mut deg_cache);
            if r_u < eps * deg_u {
                continue;
            }
            residual.insert(u, 0.0);
            *estimate.entry(u).or_insert(0.0) += alpha * r_u;
            stats.pushes_executed += 1;

            // Collect valid incident neighbors for u only (forward 1.0, reverse 0.65).
            neighbor_buf.clear();
            let mut total_w = 0.0f32;

            let (base, out_slice) = self.frozen_csr.out_edges(u);
            for (offset, e) in out_slice.iter().enumerate() {
                if (!has_tombstones || !self.delta.tombstones.contains(&(u, base + offset)))
                    && e.is_valid_at(as_of_epoch)
                    && (e.dst as usize) < n
                    && allow_edge(e)
                    && allow_node(&self.nodes[e.dst as usize])
                {
                    let (_, hub_v) = effective_deg_and_hub(e.dst, &mut deg_cache);
                    let w = e.weight.max(0.01) * hub_v;
                    neighbor_buf.push((e.dst, w));
                    total_w += w;
                }
            }
            for &(src, g_idx) in self.frozen_csr.in_edges(u) {
                if !has_tombstones || !self.delta.tombstones.contains(&(src, g_idx)) {
                    let e = &self.frozen_csr.edges[g_idx];
                    if e.is_valid_at(as_of_epoch)
                        && (src as usize) < n
                        && allow_edge(e)
                        && allow_node(&self.nodes[src as usize])
                    {
                        let (_, hub_v) = effective_deg_and_hub(src, &mut deg_cache);
                        let w = e.weight.max(0.01) * 0.65 * hub_v;
                        neighbor_buf.push((src, w));
                        total_w += w;
                    }
                }
            }
            if has_delta {
                if let Some(added) = delta_out.get(&u) {
                    for e in added {
                        if (e.dst as usize) < n && allow_node(&self.nodes[e.dst as usize]) {
                            let (_, hub_v) = effective_deg_and_hub(e.dst, &mut deg_cache);
                            let w = e.weight.max(0.01) * hub_v;
                            neighbor_buf.push((e.dst, w));
                            total_w += w;
                        }
                    }
                }
                if let Some(added_in) = delta_in.get(&u) {
                    for &(src, e) in added_in {
                        if (src as usize) < n && allow_node(&self.nodes[src as usize]) {
                            let (_, hub_v) = effective_deg_and_hub(src, &mut deg_cache);
                            let w = e.weight.max(0.01) * 0.65 * hub_v;
                            neighbor_buf.push((src, w));
                            total_w += w;
                        }
                    }
                }
            }

            if total_w <= 1e-12 {
                // Dangling node: teleport remaining (1 - alpha) * r_u back to seed distribution.
                let back_mass = damp * r_u;
                for &(seed_id, seed_w) in &norm_seeds {
                    let entry = residual.entry(seed_id).or_insert(0.0);
                    *entry += back_mass * seed_w;
                    let (deg_s, _) = effective_deg_and_hub(seed_id, &mut deg_cache);
                    if *entry >= eps * deg_s && in_queue.insert(seed_id) {
                        queue.push_back(seed_id);
                    }
                }
                continue;
            }

            let scale = damp * r_u / total_w;
            for &(v, w) in &neighbor_buf {
                touched.insert(v);
                let entry = residual.entry(v).or_insert(0.0);
                *entry += scale * w;
                let (deg_v, _) = effective_deg_and_hub(v, &mut deg_cache);
                if *entry >= eps * deg_v && in_queue.insert(v) {
                    queue.push_back(v);
                }
            }
        }

        // Fold any sub-epsilon residual mass gently into estimate (`alpha * r`) so isolated or
        // low-residual frontier neighbors retain monotonic non-zero ranking signal.
        for (node_id, r) in residual {
            if r > 1e-9 {
                *estimate.entry(node_id).or_insert(0.0) += alpha * r;
            }
        }

        stats.nodes_touched = touched.len();

        let mut ranked: Vec<(NodeId, f32)> =
            estimate.into_iter().filter(|&(_, s)| s > 1e-6).collect();
        ranked.sort_by(|a, b| {
            b.1.partial_cmp(&a.1)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then_with(|| a.0.cmp(&b.0))
        });
        ranked.truncate(top_k);
        let out = ranked
            .into_iter()
            .map(|(id, score)| (self.nodes[id as usize].clone(), score))
            .collect();
        (out, stats)
    }

    /// Personalized PageRank entry point backed by zero-O(N)-allocation Andersen-Chung-Lang
    /// sparse local push-PPR (`alpha`, default `epsilon = 1e-4`).
    ///
    /// Preserves signature compatibility for existing callers while eliminating v1's per-query
    /// `O(N)` full-graph allocations and dense power iterations.
    pub fn personalized_pagerank(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        _iterations: usize,
        top_k: usize,
    ) -> Vec<(NodeMeta, f32)> {
        self.sparse_push_ppr(seeds, as_of_epoch, alpha, DEFAULT_PPR_EPSILON, top_k)
    }

    /// Bounded 1–2 hop neighborhood expansion for `kb_graph` using default node/edge caps.
    pub fn expand_hops(
        &self,
        seed_keys: &[String],
        direction: &str,
        edge_filter: &[EdgeKind],
        max_hops: usize,
        as_of_epoch: Option<i64>,
    ) -> GraphExpansionResult {
        let opts = ExpandOptions {
            direction: direction.to_string(),
            edge_filter: edge_filter.to_vec(),
            max_hops,
            as_of_epoch,
            max_nodes: DEFAULT_EXPAND_MAX_NODES,
            max_edges: DEFAULT_EXPAND_MAX_EDGES,
        };
        self.expand_hops_filtered(seed_keys, &opts, |_| true, |_| true)
    }

    /// Bounded 1–2 hop neighborhood expansion with explicit node/edge caps, per-node visibility
    /// predicate (`allow_node`, enforced on BOTH seeds and traversed neighbors), and per-edge
    /// visibility predicate (`allow_edge`, enforced on BOTH CSR and delta edges).
    pub fn expand_hops_filtered<FN, FE>(
        &self,
        seed_keys: &[String],
        opts: &ExpandOptions,
        allow_node: FN,
        allow_edge: FE,
    ) -> GraphExpansionResult
    where
        FN: Fn(&NodeMeta) -> bool,
        FE: Fn(&CsrEdge) -> bool,
    {
        let hops = opts.max_hops.clamp(1, 2);
        let allow_out = matches!(opts.direction.as_str(), "out" | "both" | "");
        let allow_in = matches!(opts.direction.as_str(), "in" | "both" | "");

        let mut acc = ExpandAccumulator::new(opts.max_nodes, opts.max_edges);

        for key in seed_keys.iter().take(5) {
            if acc.out_nodes.len() >= opts.max_nodes {
                break;
            }
            if let Some(id) = self.find_node_fuzzy(key)
                && let Some(meta) = self.nodes.get(id as usize)
                && allow_node(meta)
                && acc.visited.insert(id)
            {
                acc.queue.push_back((id, 0));
                acc.out_nodes.push(meta.clone());
            }
        }

        while let Some((u, depth)) = acc.queue.pop_front() {
            if acc.out_edges.len() >= opts.max_edges {
                break;
            }
            if depth >= hops {
                continue;
            }
            let u_key = self.nodes[u as usize].key.clone();
            let next_depth = depth + 1;

            if allow_out {
                let (base, slice) = self.frozen_csr.out_edges(u);
                for (off, e) in slice.iter().enumerate() {
                    if acc.out_edges.len() >= opts.max_edges {
                        break;
                    }
                    if self.delta.tombstones.contains(&(u, base + off))
                        || !e.is_valid_at(opts.as_of_epoch)
                        || (!opts.edge_filter.is_empty() && !opts.edge_filter.contains(&e.kind))
                        || !allow_edge(e)
                    {
                        continue;
                    }
                    acc.try_visit(
                        &self.nodes,
                        VisitStep {
                            neighbor_id: e.dst,
                            is_outgoing: true,
                            u_key: &u_key,
                            edge: e,
                            next_depth,
                        },
                        &allow_node,
                    );
                }
                for (src, e) in &self.delta.added_edges {
                    if acc.out_edges.len() >= opts.max_edges {
                        break;
                    }
                    if *src != u
                        || !e.is_valid_at(opts.as_of_epoch)
                        || (!opts.edge_filter.is_empty() && !opts.edge_filter.contains(&e.kind))
                        || !allow_edge(e)
                    {
                        continue;
                    }
                    acc.try_visit(
                        &self.nodes,
                        VisitStep {
                            neighbor_id: e.dst,
                            is_outgoing: true,
                            u_key: &u_key,
                            edge: e,
                            next_depth,
                        },
                        &allow_node,
                    );
                }
            }

            if allow_in {
                for &(src, g_idx) in self.frozen_csr.in_edges(u) {
                    if acc.out_edges.len() >= opts.max_edges {
                        break;
                    }
                    if self.delta.tombstones.contains(&(src, g_idx)) {
                        continue;
                    }
                    let e = &self.frozen_csr.edges[g_idx];
                    if !e.is_valid_at(opts.as_of_epoch)
                        || (!opts.edge_filter.is_empty() && !opts.edge_filter.contains(&e.kind))
                        || !allow_edge(e)
                    {
                        continue;
                    }
                    acc.try_visit(
                        &self.nodes,
                        VisitStep {
                            neighbor_id: src,
                            is_outgoing: false,
                            u_key: &u_key,
                            edge: e,
                            next_depth,
                        },
                        &allow_node,
                    );
                }
                for (src, e) in &self.delta.added_edges {
                    if acc.out_edges.len() >= opts.max_edges {
                        break;
                    }
                    if e.dst != u
                        || !e.is_valid_at(opts.as_of_epoch)
                        || (!opts.edge_filter.is_empty() && !opts.edge_filter.contains(&e.kind))
                        || !allow_edge(e)
                    {
                        continue;
                    }
                    acc.try_visit(
                        &self.nodes,
                        VisitStep {
                            neighbor_id: *src,
                            is_outgoing: false,
                            u_key: &u_key,
                            edge: e,
                            next_depth,
                        },
                        &allow_node,
                    );
                }
            }
        }

        GraphExpansionResult {
            nodes: acc.out_nodes,
            edges: acc.out_edges,
        }
    }

    /// Returns `true` iff `node_id` has at least one live (non-tombstoned CSR or delta)
    /// incident edge (incoming or outgoing) satisfying `allow_edge`.
    pub fn has_live_edge_matching<FE>(&self, node_id: NodeId, allow_edge: FE) -> bool
    where
        FE: Fn(&CsrEdge) -> bool,
    {
        let (base, out_slice) = self.frozen_csr.out_edges(node_id);
        for (off, e) in out_slice.iter().enumerate() {
            if !self.delta.tombstones.contains(&(node_id, base + off)) && allow_edge(e) {
                return true;
            }
        }
        for &(src, g_idx) in self.frozen_csr.in_edges(node_id) {
            if !self.delta.tombstones.contains(&(src, g_idx))
                && allow_edge(&self.frozen_csr.edges[g_idx])
            {
                return true;
            }
        }
        for (src, e) in &self.delta.added_edges {
            if (*src == node_id || e.dst == node_id) && allow_edge(e) {
                return true;
            }
        }
        false
    }

    pub fn find_node_fuzzy(&self, key_or_path: &str) -> Option<NodeId> {
        if let Some(id) = self.key_to_id.get(key_or_path) {
            return Some(*id);
        }
        let doc_key = format!("doc:{key_or_path}");
        if let Some(id) = self.key_to_id.get(&doc_key) {
            return Some(*id);
        }
        let ent_key = format!("ent:{}", key_or_path.to_ascii_lowercase());
        if let Some(id) = self.key_to_id.get(&ent_key) {
            return Some(*id);
        }
        None
    }
}

/// Traversal options for `GraphSnapshot::expand_hops_filtered`.
#[derive(Debug, Clone)]
pub struct ExpandOptions {
    pub direction: String,
    pub edge_filter: Vec<EdgeKind>,
    pub max_hops: usize,
    pub as_of_epoch: Option<i64>,
    pub max_nodes: usize,
    pub max_edges: usize,
}

impl Default for ExpandOptions {
    fn default() -> Self {
        Self {
            direction: "both".to_string(),
            edge_filter: Vec::new(),
            max_hops: 1,
            as_of_epoch: None,
            max_nodes: DEFAULT_EXPAND_MAX_NODES,
            max_edges: DEFAULT_EXPAND_MAX_EDGES,
        }
    }
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ExpandedEdge {
    pub src: String,
    pub dst: String,
    pub kind: String,
    pub weight: f32,
    pub hop: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct GraphExpansionResult {
    pub nodes: Vec<NodeMeta>,
    pub edges: Vec<ExpandedEdge>,
}

struct VisitStep<'a> {
    neighbor_id: NodeId,
    is_outgoing: bool,
    u_key: &'a str,
    edge: &'a CsrEdge,
    next_depth: usize,
}

struct ExpandAccumulator {
    visited: HashSet<NodeId>,
    seen_edges: HashSet<(String, String, &'static str)>,
    queue: VecDeque<(NodeId, usize)>,
    out_nodes: Vec<NodeMeta>,
    out_edges: Vec<ExpandedEdge>,
    max_nodes: usize,
    max_edges: usize,
}

impl ExpandAccumulator {
    fn new(max_nodes: usize, max_edges: usize) -> Self {
        Self {
            visited: HashSet::new(),
            seen_edges: HashSet::new(),
            queue: VecDeque::new(),
            out_nodes: Vec::new(),
            out_edges: Vec::new(),
            max_nodes,
            max_edges,
        }
    }

    fn try_visit<F>(&mut self, nodes: &[NodeMeta], step: VisitStep<'_>, allow_node: &F)
    where
        F: Fn(&NodeMeta) -> bool,
    {
        if self.out_edges.len() >= self.max_edges {
            return;
        }
        let Some(neighbor_meta) = nodes.get(step.neighbor_id as usize) else {
            return;
        };
        if !allow_node(neighbor_meta) {
            return;
        }
        let already_visited = self.visited.contains(&step.neighbor_id);
        if !already_visited && self.out_nodes.len() >= self.max_nodes {
            return;
        }
        let (src, dst) = if step.is_outgoing {
            (step.u_key, neighbor_meta.key.as_str())
        } else {
            (neighbor_meta.key.as_str(), step.u_key)
        };
        if self
            .seen_edges
            .insert((src.to_string(), dst.to_string(), step.edge.kind.as_str()))
        {
            self.out_edges.push(ExpandedEdge {
                src: src.to_string(),
                dst: dst.to_string(),
                kind: step.edge.kind.as_str().to_string(),
                weight: step.edge.weight,
                hop: step.next_depth,
            });
        }
        if !already_visited && self.visited.insert(step.neighbor_id) {
            self.out_nodes.push(neighbor_meta.clone());
            self.queue.push_back((step.neighbor_id, step.next_depth));
        }
    }
}

/// Thread-safe lock-free graph manager using `ArcSwap<GraphSnapshot>`.
pub struct LiveGraph {
    snapshot: ArcSwap<GraphSnapshot>,
    next_node_id: AtomicU32,
    write_lock: Mutex<()>,
    compaction_threshold: usize,
}

impl LiveGraph {
    pub fn new(compaction_threshold: usize) -> Self {
        Self {
            snapshot: ArcSwap::from_pointee(GraphSnapshot::default()),
            next_node_id: AtomicU32::new(0),
            write_lock: Mutex::new(()),
            compaction_threshold: compaction_threshold.max(16),
        }
    }

    /// Zero-lock snapshot load for concurrent queries (`<10 ns`).
    pub fn snapshot(&self) -> Arc<GraphSnapshot> {
        self.snapshot.load_full()
    }

    /// Rebuild a clean `FrozenCsr` from a complete edge list (used on boot & `kb reindex`),
    /// preserving monotonic never-reused `NodeId` semantics across reloads.
    pub fn rebuild_from_edges(&self, edges: Vec<GraphEdgeInput>) {
        let _guard = self.write_lock.lock();
        let prev = self.snapshot.load_full();
        let mut nodes = Arc::clone(&prev.nodes);
        let mut key_to_id = Arc::clone(&prev.key_to_id);

        let mut raw_edges = Vec::with_capacity(edges.len());
        for input in edges {
            let src_id = self.intern_node_cow(
                &mut nodes,
                &mut key_to_id,
                input.src_key,
                input.src_kind,
                input.src_label,
                input.src_path,
            );
            let dst_id = self.intern_node_cow(
                &mut nodes,
                &mut key_to_id,
                input.dst_key,
                input.dst_kind,
                input.dst_label,
                input.dst_path,
            );
            raw_edges.push((
                src_id,
                CsrEdge {
                    dst: dst_id,
                    kind: input.kind,
                    weight: input.weight,
                    valid_from_epoch: input.valid_from_epoch,
                    valid_until_epoch: input.valid_until_epoch,
                    source_doc_path: input.source_doc_path,
                },
            ));
        }

        let frozen_csr = Arc::new(FrozenCsr::build(nodes.len(), raw_edges));
        self.snapshot.store(Arc::new(GraphSnapshot {
            frozen_csr,
            delta: DeltaOverlay::default(),
            nodes,
            key_to_id,
        }));
    }

    /// Apply a live document update atomically via `DeltaOverlay` (`<0.1 ms`):
    /// O(doc_edges) tombstoning via `FrozenCsr::doc_edge_index`, O(1) `Arc<FrozenCsr>` share,
    /// copy-on-write node table (zero clone when nodes already exist), and automatic compaction
    /// if `delta.len() > compaction_threshold`.
    pub fn apply_doc_delta(&self, doc_path: &str, new_edges: Vec<GraphEdgeInput>) {
        let _guard = self.write_lock.lock();
        let prev = self.snapshot.load_full();
        let mut nodes = Arc::clone(&prev.nodes);
        let mut key_to_id = Arc::clone(&prev.key_to_id);
        let mut delta = prev.delta.clone();

        // Remove any prior delta edges belonging to this doc
        delta
            .added_edges
            .retain(|(_, e)| e.source_doc_path.as_deref() != Some(doc_path));

        // O(doc_edges) tombstone lookup in frozen CSR index
        if let Some(entries) = prev.frozen_csr.doc_edge_index.get(doc_path) {
            for &pair in entries {
                delta.tombstones.insert(pair);
            }
        }

        for input in new_edges {
            let src_id = self.intern_node_cow(
                &mut nodes,
                &mut key_to_id,
                input.src_key,
                input.src_kind,
                input.src_label,
                input.src_path,
            );
            let dst_id = self.intern_node_cow(
                &mut nodes,
                &mut key_to_id,
                input.dst_key,
                input.dst_kind,
                input.dst_label,
                input.dst_path,
            );
            delta.added_edges.push((
                src_id,
                CsrEdge {
                    dst: dst_id,
                    kind: input.kind,
                    weight: input.weight,
                    valid_from_epoch: input.valid_from_epoch,
                    valid_until_epoch: input.valid_until_epoch,
                    source_doc_path: input.source_doc_path,
                },
            ));
        }

        let should_compact = delta.len() > self.compaction_threshold;
        if should_compact {
            let compacted = Self::compact_snapshot(&prev.frozen_csr, &delta, nodes, key_to_id);
            self.snapshot.store(Arc::new(compacted));
        } else {
            self.snapshot.store(Arc::new(GraphSnapshot {
                frozen_csr: Arc::clone(&prev.frozen_csr),
                delta,
                nodes,
                key_to_id,
            }));
        }
    }

    /// Explicitly compact `DeltaOverlay` into a fresh `FrozenCsr` (called on idle >30s or `kb compact`).
    pub fn compact_now(&self) -> usize {
        let _guard = self.write_lock.lock();
        let prev = self.snapshot.load_full();
        let delta_len = prev.delta.len();
        if delta_len == 0 {
            return 0;
        }
        let compacted = Self::compact_snapshot(
            &prev.frozen_csr,
            &prev.delta,
            Arc::clone(&prev.nodes),
            Arc::clone(&prev.key_to_id),
        );
        self.snapshot.store(Arc::new(compacted));
        delta_len
    }

    fn compact_snapshot(
        frozen: &FrozenCsr,
        delta: &DeltaOverlay,
        nodes: Arc<Vec<NodeMeta>>,
        key_to_id: Arc<HashMap<String, NodeId>>,
    ) -> GraphSnapshot {
        let mut live_edges = Vec::with_capacity(
            frozen.edges.len().saturating_sub(delta.tombstones.len()) + delta.added_edges.len(),
        );
        for src in 0..frozen.node_count {
            let u = src as NodeId;
            let (base, slice) = frozen.out_edges(u);
            for (off, e) in slice.iter().enumerate() {
                if !delta.tombstones.contains(&(u, base + off)) {
                    live_edges.push((u, e.clone()));
                }
            }
        }
        live_edges.extend(delta.added_edges.iter().cloned());
        let new_frozen = Arc::new(FrozenCsr::build(nodes.len(), live_edges));
        GraphSnapshot {
            frozen_csr: new_frozen,
            delta: DeltaOverlay::default(),
            nodes,
            key_to_id,
        }
    }

    fn intern_node_cow(
        &self,
        nodes: &mut Arc<Vec<NodeMeta>>,
        key_to_id: &mut Arc<HashMap<String, NodeId>>,
        key: String,
        kind: NodeKind,
        label: String,
        path: Option<String>,
    ) -> NodeId {
        if let Some(&id) = key_to_id.get(&key) {
            let needs_update = nodes.get(id as usize).is_some_and(|meta| {
                (meta.path.is_none() && path.is_some())
                    || (meta.label.is_empty() && !label.is_empty())
            });
            if needs_update && let Some(meta) = Arc::make_mut(nodes).get_mut(id as usize) {
                if meta.path.is_none() && path.is_some() {
                    meta.path = path;
                }
                if meta.label.is_empty() && !label.is_empty() {
                    meta.label = label;
                }
            }
            return id;
        }
        let id = self.next_node_id.fetch_add(1, Ordering::Relaxed);
        let nodes_mut = Arc::make_mut(nodes);
        debug_assert_eq!(id as usize, nodes_mut.len());
        nodes_mut.push(NodeMeta {
            id,
            key: key.clone(),
            kind,
            label,
            path,
        });
        Arc::make_mut(key_to_id).insert(key, id);
        id
    }
}

/// Configuration for O(log E) ANN k-NN synonymy discovery over `claims_vec__<space_id>`.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct AnnSynonymyConfig {
    /// Number of nearest neighbors queried per claim (`k=5` per blueprint §2.5).
    pub k_neighbors: usize,
    /// Minimum cosine similarity threshold (`0.88` per blueprint §2.5).
    pub min_cosine: f32,
    /// Weight assigned to emitted [`EdgeKind::Synonymy`] edges.
    pub edge_weight: f32,
}

impl Default for AnnSynonymyConfig {
    fn default() -> Self {
        Self {
            k_neighbors: 5,
            min_cosine: 0.88,
            edge_weight: 0.70,
        }
    }
}

/// Discover entity/claim synonymy edges via O(log E) ANN k-NN lookup (`SearchIndex::search_claim_neighbors`),
/// replacing v1's O(E²) pairwise lexical synonymy loop.
///
/// Safety invariants:
/// - Skips `local_only` and `proposed` claims fail-closed.
/// - Excludes pairs that co-occur under `contradicts` or `compares_to` predicates.
/// - Excludes pairs with conflicting numeric/version sequences (e.g. `CacheV1` vs `CacheV2`).
/// - Deduplicates undirected pairs cleanly.
pub async fn discover_ann_synonymy_edges<S: SearchIndex + ?Sized>(
    search: &S,
    space_id: &str,
    claims: &[IndexClaimRecord],
    config: AnnSynonymyConfig,
) -> KbResult<Vec<GraphEdgeInput>> {
    if claims.is_empty() || config.k_neighbors == 0 {
        return Ok(Vec::new());
    }

    // Build exclusion set in O(E) for contradicted/compared pairs.
    let mut excluded_pairs: HashSet<(String, String)> = HashSet::new();
    for c in claims {
        if c.privacy == PrivacyLevel::LocalOnly || c.status == DocStatus::Proposed {
            continue;
        }
        if matches!(
            RelationPredicate::parse(&c.predicate),
            Some(RelationPredicate::Contradicts | RelationPredicate::ComparesTo)
        ) {
            let s = c.subject.trim().to_ascii_lowercase();
            let o = c.object.trim().to_ascii_lowercase();
            if !s.is_empty() && !o.is_empty() {
                excluded_pairs.insert(ordered_entity_pair(&s, &o));
            }
        }
    }

    let mut seen_pairs: HashSet<(String, String)> = HashSet::new();
    let mut edges: Vec<GraphEdgeInput> = Vec::new();
    let query_k = config.k_neighbors.saturating_add(1);

    for claim in claims {
        if claim.privacy == PrivacyLevel::LocalOnly
            || claim.status == DocStatus::Proposed
            || claim.vector.is_empty()
        {
            continue;
        }
        let norm_a = claim.subject.trim().to_ascii_lowercase();
        if norm_a.is_empty() {
            continue;
        }

        let neighbors = search
            .search_claim_neighbors(space_id, &claim.vector, query_k, config.min_cosine)
            .await?;

        for neighbor in neighbors {
            if neighbor.claim_id == claim.claim_id
                || neighbor.privacy == PrivacyLevel::LocalOnly
                || neighbor.status == DocStatus::Proposed
                || neighbor.cosine < config.min_cosine
            {
                continue;
            }
            let norm_b = neighbor.subject.trim().to_ascii_lowercase();
            if norm_b.is_empty() || norm_a == norm_b {
                continue;
            }
            let pair = ordered_entity_pair(&norm_a, &norm_b);
            if excluded_pairs.contains(&pair)
                || has_conflicting_digit_sequences(&pair.0, &pair.1)
                || !seen_pairs.insert(pair.clone())
            {
                continue;
            }

            edges.push(GraphEdgeInput {
                src_key: format!("ent:{}", pair.0),
                src_kind: NodeKind::Entity,
                src_label: pair.0.clone(),
                src_path: None,
                dst_key: format!("ent:{}", pair.1),
                dst_kind: NodeKind::Entity,
                dst_label: pair.1.clone(),
                dst_path: None,
                kind: EdgeKind::Synonymy,
                weight: config.edge_weight,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("_synonymy".to_string()),
            });
        }
    }

    Ok(edges)
}

/// Returns `true` when two entity labels contain differing digit sequences (e.g. `CacheV1` vs `CacheV2`).
pub fn has_conflicting_digit_sequences(a: &str, b: &str) -> bool {
    let digits_a = extract_digit_sequences(a);
    let digits_b = extract_digit_sequences(b);
    (!digits_a.is_empty() || !digits_b.is_empty()) && digits_a != digits_b
}

fn extract_digit_sequences(s: &str) -> Vec<String> {
    let mut seqs = Vec::new();
    let mut cur = String::new();
    for ch in s.chars() {
        if ch.is_ascii_digit() {
            cur.push(ch);
        } else if !cur.is_empty() {
            seqs.push(std::mem::take(&mut cur));
        }
    }
    if !cur.is_empty() {
        seqs.push(cur);
    }
    seqs
}

fn ordered_entity_pair(a: &str, b: &str) -> (String, String) {
    if a <= b {
        (a.to_string(), b.to_string())
    } else {
        (b.to_string(), a.to_string())
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mk_edge(
        src: &str,
        dst: &str,
        kind: EdgeKind,
        valid_until: Option<i64>,
        doc: &str,
    ) -> GraphEdgeInput {
        GraphEdgeInput {
            src_key: src.into(),
            src_kind: NodeKind::Document,
            src_label: src.into(),
            src_path: Some(src.into()),
            dst_key: dst.into(),
            dst_kind: NodeKind::Document,
            dst_label: dst.into(),
            dst_path: Some(dst.into()),
            kind,
            weight: 1.0,
            valid_from_epoch: None,
            valid_until_epoch: valid_until,
            source_doc_path: Some(doc.into()),
        }
    }

    #[test]
    fn multi_hop_ppr_traverses_three_hops_and_respects_bitemporal_masking() {
        let g = LiveGraph::new(256);
        g.rebuild_from_edges(vec![
            mk_edge("doc:A", "doc:B", EdgeKind::Wikilink, None, "A"),
            mk_edge("doc:B", "doc:C", EdgeKind::DependsOn, None, "B"),
            mk_edge("doc:C", "doc:D", EdgeKind::ExtractedClaim, None, "C"),
            mk_edge("doc:A", "doc:OLD", EdgeKind::Wikilink, Some(1000), "A"),
        ]);

        let snap = g.snapshot();
        let seed_a = snap.get_node_id("doc:A").unwrap();

        let res = snap.personalized_pagerank(&[(seed_a, 1.0)], Some(2000), 0.15, 20, 10);
        let keys: Vec<&str> = res.iter().map(|(m, _)| m.key.as_str()).collect();
        assert!(keys.contains(&"doc:A"));
        assert!(keys.contains(&"doc:B"));
        assert!(keys.contains(&"doc:C"));
        assert!(keys.contains(&"doc:D"));
        assert!(!keys.contains(&"doc:OLD"));
    }

    #[test]
    fn delta_overlay_tombstones_and_compacts_without_reusing_node_ids() {
        let g = LiveGraph::new(4);
        g.rebuild_from_edges(vec![
            mk_edge("doc:A", "doc:B", EdgeKind::Wikilink, None, "A"),
            mk_edge("doc:A", "doc:C", EdgeKind::Wikilink, None, "A"),
        ]);
        let id_b = g.snapshot().get_node_id("doc:B").unwrap();

        g.apply_doc_delta(
            "A",
            vec![mk_edge("doc:A", "doc:D", EdgeKind::Wikilink, None, "A")],
        );
        let snap = g.snapshot();
        let exp = snap.expand_hops(&["doc:A".into()], "out", &[], 1, None);
        assert_eq!(exp.edges.len(), 1);
        assert_eq!(exp.edges[0].dst, "doc:D");
        assert!(snap.get_node_id("doc:D").unwrap() > id_b);

        g.compact_now();
        let snap2 = g.snapshot();
        assert!(snap2.delta.is_empty());
        assert_eq!(snap2.frozen_csr.frozen_degrees.len(), snap2.node_count());
        assert_eq!(snap2.frozen_csr.hub_norm_table.len(), snap2.node_count());
        let exp2 = snap2.expand_hops(&["doc:A".into()], "out", &[], 1, None);
        assert_eq!(exp2.edges.len(), 1);
        assert_eq!(exp2.edges[0].dst, "doc:D");
    }

    #[test]
    fn hub_degree_normalization_prevents_hub_swallowing() {
        let g = LiveGraph::new(256);
        let mut edges = vec![
            mk_edge("doc:Seed", "doc:Hub", EdgeKind::Wikilink, None, "Seed"),
            mk_edge("doc:Seed", "doc:Specific", EdgeKind::Wikilink, None, "Seed"),
        ];
        for i in 0..40 {
            edges.push(mk_edge(
                "doc:Hub",
                &format!("doc:Spoke{i}"),
                EdgeKind::Wikilink,
                None,
                "Hub",
            ));
        }
        g.rebuild_from_edges(edges);
        let snap = g.snapshot();
        let seed = snap.get_node_id("doc:Seed").unwrap();
        let hub_id = snap.get_node_id("doc:Hub").unwrap();
        let spec_id = snap.get_node_id("doc:Specific").unwrap();

        // Precomputed tables are populated at snapshot build time.
        assert!(snap.frozen_csr.degree(hub_id) >= 41.0);
        assert!(snap.frozen_csr.hub_norm(spec_id) > snap.frozen_csr.hub_norm(hub_id));

        let res = snap.personalized_pagerank(&[(seed, 1.0)], None, 0.15, 20, 10);
        let specific_score = res.iter().find(|(m, _)| m.key == "doc:Specific").unwrap().1;
        let hub_score = res.iter().find(|(m, _)| m.key == "doc:Hub").unwrap().1;
        assert!(
            specific_score > hub_score,
            "expected specific ({specific_score}) > hub ({hub_score})"
        );
    }

    #[test]
    fn new_phase1_edge_kinds_roundtrip_and_traverse() {
        for (kind, s) in [
            (EdgeKind::MarkdownLink, "markdown_link"),
            (EdgeKind::Cites, "cites"),
            (EdgeKind::PostmortemOf, "postmortem_of"),
            (EdgeKind::ImplementsPolicy, "implements_policy"),
            (EdgeKind::Contradicts, "contradicts"),
        ] {
            assert_eq!(kind.as_str(), s);
            assert_eq!(EdgeKind::parse(s), kind);
        }

        let g = LiveGraph::new(64);
        g.rebuild_from_edges(vec![
            mk_edge("doc:PM1", "doc:RFC1", EdgeKind::PostmortemOf, None, "PM1"),
            mk_edge(
                "doc:RFC1",
                "doc:POL1",
                EdgeKind::ImplementsPolicy,
                None,
                "RFC1",
            ),
            mk_edge("doc:POL1", "doc:ADR1", EdgeKind::Cites, None, "POL1"),
            mk_edge("doc:ADR2", "doc:ADR1", EdgeKind::Contradicts, None, "ADR2"),
            mk_edge(
                "doc:PM1",
                "doc:Runbook",
                EdgeKind::MarkdownLink,
                None,
                "PM1",
            ),
        ]);
        let snap = g.snapshot();
        let exp = snap.expand_hops(
            &["doc:PM1".into()],
            "out",
            &[EdgeKind::PostmortemOf, EdgeKind::ImplementsPolicy],
            2,
            None,
        );
        let keys: HashSet<&str> = exp.nodes.iter().map(|n| n.key.as_str()).collect();
        assert!(keys.contains("doc:PM1"));
        assert!(keys.contains("doc:RFC1"));
        assert!(keys.contains("doc:POL1"));
        assert!(!keys.contains("doc:Runbook"));
    }

    #[test]
    fn sparse_push_ppr_touches_only_local_neighborhood_on_large_graph() {
        let g = LiveGraph::new(1024);
        let mut edges = vec![
            mk_edge(
                "doc:TargetA",
                "doc:TargetB",
                EdgeKind::MarkdownLink,
                None,
                "TargetA",
            ),
            mk_edge(
                "doc:TargetB",
                "doc:TargetC",
                EdgeKind::Cites,
                None,
                "TargetB",
            ),
            mk_edge(
                "doc:TargetC",
                "doc:TargetD",
                EdgeKind::ImplementsPolicy,
                None,
                "TargetC",
            ),
        ];
        // Add 5,000 unrelated background nodes/edges in separate components.
        for i in 0..5_000 {
            edges.push(mk_edge(
                &format!("doc:Bg{i}"),
                &format!("doc:BgNext{i}"),
                EdgeKind::Wikilink,
                None,
                "Bg",
            ));
        }
        g.rebuild_from_edges(edges);
        let snap = g.snapshot();
        assert!(snap.node_count() >= 10_000);

        let seed_a = snap.get_node_id("doc:TargetA").unwrap();
        let t0 = std::time::Instant::now();
        let (ranked, stats) =
            snap.sparse_push_ppr_with_stats(&[(seed_a, 1.0)], None, 0.15, 1e-4, 10);
        let elapsed_ms = t0.elapsed().as_millis();

        assert_eq!(
            stats.nodes_touched, 4,
            "must touch ONLY active 4-node neighborhood"
        );
        assert!(stats.total_nodes >= 10_000);
        assert!(
            elapsed_ms < 50,
            "sparse push-PPR on 10K-node graph should be sub-millisecond, took {elapsed_ms}ms"
        );
        assert_eq!(ranked.len(), 4);
        let keys: Vec<&str> = ranked.iter().map(|(m, _)| m.key.as_str()).collect();
        assert!(keys.contains(&"doc:TargetA"));
        assert!(keys.contains(&"doc:TargetB"));
        assert!(keys.contains(&"doc:TargetC"));
        assert!(keys.contains(&"doc:TargetD"));
        // Seed A and direct neighbor B must occupy top-2 ahead of multi-hop C and D,
        // and total probability mass over the connected component must sum close to 1.0.
        assert!(keys[0] == "doc:TargetA" || keys[0] == "doc:TargetB");
        assert!(keys[1] == "doc:TargetA" || keys[1] == "doc:TargetB");
        assert_eq!(keys[3], "doc:TargetD");
        let total_mass: f32 = ranked.iter().map(|(_, s)| *s).sum();
        assert!(
            (total_mass - 1.0).abs() < 0.05,
            "expected PPR probability mass near 1.0, got {total_mass}"
        );
    }

    #[test]
    fn sparse_push_ppr_filtered_isolates_private_degrees_and_conserves_sub_epsilon_mass() {
        // Graph 1: PublicA -> PublicB -> PublicC (pure public baseline)
        let g_clean = LiveGraph::new(128);
        g_clean.rebuild_from_edges(vec![
            mk_edge(
                "doc:PublicA",
                "doc:PublicB",
                EdgeKind::MarkdownLink,
                None,
                "PublicA",
            ),
            mk_edge(
                "doc:PublicB",
                "doc:PublicC",
                EdgeKind::Cites,
                None,
                "PublicB",
            ),
        ]);

        // Graph 2: Same public edges PLUS 40 secret edges attached to PublicB.
        let mut mixed_edges = vec![
            mk_edge(
                "doc:PublicA",
                "doc:PublicB",
                EdgeKind::MarkdownLink,
                None,
                "PublicA",
            ),
            mk_edge(
                "doc:PublicB",
                "doc:PublicC",
                EdgeKind::Cites,
                None,
                "PublicB",
            ),
        ];
        for i in 0..40 {
            mixed_edges.push(mk_edge(
                "doc:PublicB",
                &format!("doc:Secret{i}"),
                EdgeKind::Wikilink,
                None,
                "secrets/hidden.md",
            ));
        }
        let g_mixed = LiveGraph::new(128);
        g_mixed.rebuild_from_edges(mixed_edges);

        let snap_clean = g_clean.snapshot();
        let snap_mixed = g_mixed.snapshot();
        let seed_clean = snap_clean.get_node_id("doc:PublicA").unwrap();
        let seed_mixed = snap_mixed.get_node_id("doc:PublicA").unwrap();

        let ppr_clean = snap_clean.sparse_push_ppr(&[(seed_clean, 1.0)], None, 0.15, 1e-4, 10);
        let ppr_filtered = snap_mixed.sparse_push_ppr_filtered(
            &[(seed_mixed, 1.0)],
            None,
            0.15,
            1e-4,
            10,
            |m| !m.key.contains("Secret"),
            |e| e.source_doc_path.as_deref() != Some("secrets/hidden.md"),
        );

        assert_eq!(ppr_filtered.len(), ppr_clean.len());
        for ((mc, sc), (mf, sf)) in ppr_clean.iter().zip(ppr_filtered.iter()) {
            assert_eq!(mc.key, mf.key);
            assert!(
                (sc - sf).abs() < 1e-5,
                "private edges must not distort filtered PPR scores for {}: clean={sc}, filtered={sf}",
                mc.key
            );
        }

        // Sub-epsilon seed mass conservation check (no double-counting when seed weight < eps*deg).
        let seed_c = snap_clean.get_node_id("doc:PublicC").unwrap();
        let tiny_seed_res =
            snap_clean.sparse_push_ppr(&[(seed_clean, 1.0), (seed_c, 1e-5)], None, 0.15, 0.25, 10);
        let mass_sum: f32 = tiny_seed_res.iter().map(|(_, s)| *s).sum();
        assert!(
            mass_sum <= 1.0 + 1e-4,
            "PPR total mass must never exceed 1.0 (got {mass_sum})"
        );
    }

    #[test]
    fn expand_hops_caps_large_synthetic_graph_to_default_limits() {
        let g = LiveGraph::new(1024);
        let mut edges = Vec::new();
        for i in 0..100 {
            edges.push(mk_edge(
                "doc:Hub",
                &format!("doc:N{i}"),
                EdgeKind::Wikilink,
                None,
                "Hub",
            ));
            edges.push(mk_edge(
                &format!("doc:N{i}"),
                &format!("doc:Leaf{i}"),
                EdgeKind::Wikilink,
                None,
                &format!("N{i}"),
            ));
        }
        g.rebuild_from_edges(edges);
        let snap = g.snapshot();
        let res = snap.expand_hops(&["doc:Hub".into()], "both", &[], 2, None);
        assert!(res.nodes.len() <= DEFAULT_EXPAND_MAX_NODES);
        assert!(res.edges.len() <= DEFAULT_EXPAND_MAX_EDGES);
        assert_eq!(res.nodes.len(), DEFAULT_EXPAND_MAX_NODES);
    }

    #[test]
    fn expand_hops_filtered_enforces_caps_across_csr_and_delta_and_filters_seeds_and_neighbors() {
        let g = LiveGraph::new(1024);
        let mut edges = vec![
            mk_edge(
                "doc:PublicSeed",
                "doc:PublicA",
                EdgeKind::Wikilink,
                None,
                "PublicSeed",
            ),
            mk_edge(
                "doc:PublicSeed",
                "doc:SecretMid",
                EdgeKind::Wikilink,
                None,
                "PublicSeed",
            ),
            mk_edge(
                "doc:SecretMid",
                "doc:PublicBehindSecret",
                EdgeKind::Wikilink,
                None,
                "SecretMid",
            ),
            mk_edge(
                "doc:SecretInbound",
                "doc:PublicSeed",
                EdgeKind::Wikilink,
                None,
                "SecretInbound",
            ),
            mk_edge(
                "doc:PublicInbound",
                "doc:PublicSeed",
                EdgeKind::Wikilink,
                None,
                "PublicInbound",
            ),
            mk_edge(
                "doc:SecretSeed",
                "doc:PublicFromSecretSeed",
                EdgeKind::Wikilink,
                None,
                "SecretSeed",
            ),
        ];
        for i in 0..30 {
            edges.push(mk_edge(
                "doc:PublicSeed",
                &format!("doc:Frozen{i}"),
                EdgeKind::Wikilink,
                None,
                "FrozenBulk",
            ));
        }
        g.rebuild_from_edges(edges);

        let mut delta_edges = vec![
            mk_edge(
                "doc:PublicSeed",
                "doc:SecretDelta",
                EdgeKind::Wikilink,
                None,
                "DeltaDoc",
            ),
            mk_edge(
                "doc:SecretDeltaIn",
                "doc:PublicSeed",
                EdgeKind::Wikilink,
                None,
                "DeltaDoc",
            ),
        ];
        for i in 0..20 {
            delta_edges.push(mk_edge(
                "doc:PublicSeed",
                &format!("doc:Delta{i}"),
                EdgeKind::Wikilink,
                None,
                "DeltaDoc",
            ));
        }
        g.apply_doc_delta("DeltaDoc", delta_edges);

        let snap = g.snapshot();
        let allow_public = |m: &NodeMeta| !m.key.contains("Secret");
        let allow_all_edges = |_: &CsrEdge| true;

        let secret_seed_res = snap.expand_hops_filtered(
            &["doc:SecretSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        assert!(secret_seed_res.nodes.is_empty());
        assert!(secret_seed_res.edges.is_empty());

        let filtered_res = snap.expand_hops_filtered(
            &["doc:PublicSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                max_nodes: 100,
                max_edges: 200,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        let node_keys: HashSet<&str> = filtered_res.nodes.iter().map(|n| n.key.as_str()).collect();
        assert!(node_keys.contains("doc:PublicSeed"));
        assert!(node_keys.contains("doc:PublicA"));
        assert!(node_keys.contains("doc:PublicInbound"));
        assert!(!node_keys.contains("doc:SecretMid"));
        assert!(!node_keys.contains("doc:SecretInbound"));
        assert!(!node_keys.contains("doc:SecretDelta"));
        assert!(!node_keys.contains("doc:SecretDeltaIn"));
        assert!(!node_keys.contains("doc:PublicBehindSecret"));

        let capped_nodes = snap.expand_hops_filtered(
            &["doc:PublicSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                max_nodes: 5,
                max_edges: 100,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        assert_eq!(capped_nodes.nodes.len(), 5);

        let capped_edges = snap.expand_hops_filtered(
            &["doc:PublicSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                max_nodes: 100,
                max_edges: 4,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        assert_eq!(capped_edges.edges.len(), 4);
    }

    #[test]
    fn expand_hops_filtered_enforces_allow_edge_and_has_live_edge_matching() {
        let g = LiveGraph::new(64);
        g.rebuild_from_edges(vec![
            GraphEdgeInput {
                src_key: "ent:gateway".into(),
                src_kind: NodeKind::Entity,
                src_label: "gateway".into(),
                src_path: Some("wiki/gateway.md".into()),
                dst_key: "ent:public_helper".into(),
                dst_kind: NodeKind::Entity,
                dst_label: "public_helper".into(),
                dst_path: None,
                kind: EdgeKind::ExtractedClaim,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("wiki/gateway.md".into()),
            },
            GraphEdgeInput {
                src_key: "ent:gateway".into(),
                src_kind: NodeKind::Entity,
                src_label: "gateway".into(),
                src_path: Some("wiki/gateway.md".into()),
                dst_key: "ent:hsm_master_key".into(),
                dst_kind: NodeKind::Entity,
                dst_label: "hsm_master_key".into(),
                dst_path: None,
                kind: EdgeKind::ExtractedClaim,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("secrets/creds.md".into()),
            },
        ]);

        g.apply_doc_delta(
            "secrets/delta.md",
            vec![GraphEdgeInput {
                src_key: "ent:gateway".into(),
                src_kind: NodeKind::Entity,
                src_label: "gateway".into(),
                src_path: Some("wiki/gateway.md".into()),
                dst_key: "ent:delta_secret_target".into(),
                dst_kind: NodeKind::Entity,
                dst_label: "delta_secret_target".into(),
                dst_path: None,
                kind: EdgeKind::ExtractedClaim,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("secrets/delta.md".into()),
            }],
        );

        let snap = g.snapshot();
        let allow_non_secret_edge = |e: &CsrEdge| {
            !e.source_doc_path
                .as_deref()
                .is_some_and(|p| p.starts_with("secrets/"))
        };

        let res = snap.expand_hops_filtered(
            &["ent:gateway".into()],
            &ExpandOptions {
                max_hops: 1,
                ..Default::default()
            },
            |_| true,
            allow_non_secret_edge,
        );
        let keys: HashSet<&str> = res.nodes.iter().map(|n| n.key.as_str()).collect();
        assert!(keys.contains("ent:gateway"));
        assert!(keys.contains("ent:public_helper"));
        assert!(!keys.contains("ent:hsm_master_key"));
        assert!(!keys.contains("ent:delta_secret_target"));

        let pub_id = snap.get_node_id("ent:public_helper").unwrap();
        let sec_id = snap.get_node_id("ent:hsm_master_key").unwrap();
        let delta_sec_id = snap.get_node_id("ent:delta_secret_target").unwrap();
        assert!(snap.has_live_edge_matching(pub_id, allow_non_secret_edge));
        assert!(!snap.has_live_edge_matching(sec_id, allow_non_secret_edge));
        assert!(!snap.has_live_edge_matching(delta_sec_id, allow_non_secret_edge));

        g.apply_doc_delta("wiki/gateway.md", Vec::new());
        let snap2 = g.snapshot();
        assert!(!snap2.has_live_edge_matching(pub_id, allow_non_secret_edge));
    }
}
