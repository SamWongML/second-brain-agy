//! Lock-free in-memory heterogeneous CSR graph (`ArcSwap<GraphSnapshot { frozen_csr, delta }>`)
//! with monotonic never-reused `NodeId`s, `<0.1 ms` live delta swaps, background compaction,
//! pre-PPR bi-temporal masking (`valid_until < as_of`), and hub degree normalization (`1 / deg(v)^0.6`).

use std::collections::{HashMap, HashSet, VecDeque};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

use arc_swap::ArcSwap;
use parking_lot::Mutex;
use serde::{Deserialize, Serialize};

pub type NodeId = u32;

/// Default hard cap on nodes returned by `GraphSnapshot::expand_hops`.
pub const DEFAULT_EXPAND_MAX_NODES: usize = 64;

/// Default hard cap on edges returned by `GraphSnapshot::expand_hops`.
pub const DEFAULT_EXPAND_MAX_EDGES: usize = 128;

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum NodeKind {
    Document,
    Chunk,
    Symbol,
    Entity,
    BipartiteClaim,
    MentalModel,
}

impl NodeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Document => "document",
            Self::Chunk => "chunk",
            Self::Symbol => "symbol",
            Self::Entity => "entity",
            Self::BipartiteClaim => "bipartite_claim",
            Self::MentalModel => "mental_model",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "chunk" => Self::Chunk,
            "symbol" => Self::Symbol,
            "entity" => Self::Entity,
            "bipartite_claim" => Self::BipartiteClaim,
            "mental_model" => Self::MentalModel,
            _ => Self::Document,
        }
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
pub enum EdgeKind {
    Wikilink,
    Supersedes,
    DependsOn,
    Imports,
    Calls,
    Defines,
    GitCochange,
    Synonymy,
    ClaimRole,
    ClaimEvidence,
    ExtractedClaim,
    DocChunk,
}

impl EdgeKind {
    pub fn as_str(&self) -> &'static str {
        match self {
            Self::Wikilink => "wikilink",
            Self::Supersedes => "supersedes",
            Self::DependsOn => "depends_on",
            Self::Imports => "imports",
            Self::Calls => "calls",
            Self::Defines => "defines",
            Self::GitCochange => "git_cochange",
            Self::Synonymy => "synonymy",
            Self::ClaimRole => "claim_role",
            Self::ClaimEvidence => "claim_evidence",
            Self::ExtractedClaim => "extracted_claim",
            Self::DocChunk => "doc_chunk",
        }
    }

    pub fn parse(s: &str) -> Self {
        match s {
            "supersedes" => Self::Supersedes,
            "depends_on" => Self::DependsOn,
            "imports" => Self::Imports,
            "calls" => Self::Calls,
            "defines" => Self::Defines,
            "git_cochange" => Self::GitCochange,
            "synonymy" => Self::Synonymy,
            "claim_role" => Self::ClaimRole,
            "claim_evidence" => Self::ClaimEvidence,
            "extracted_claim" => Self::ExtractedClaim,
            "doc_chunk" => Self::DocChunk,
            _ => Self::Wikilink,
        }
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

/// Immutable Compressed Sparse Row adjacency representation for zero-lock reads.
#[derive(Debug, Clone, Default)]
pub struct FrozenCsr {
    pub node_count: usize,
    pub offsets: Vec<usize>,
    pub edges: Vec<CsrEdge>,
    pub rev_offsets: Vec<usize>,
    pub rev_edges: Vec<(NodeId, usize)>, // (src, edge_idx_in_edges)
    /// Per-document edge index for O(doc_edges) tombstoning on live `apply_doc_delta`.
    pub doc_edge_index: HashMap<String, Vec<(NodeId, usize)>>,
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

        Self {
            node_count,
            offsets,
            edges,
            rev_offsets,
            rev_edges,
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

    /// Dual-node Personalized PageRank with:
    /// 1. Pre-PPR bi-temporal edge masking (`valid_until < as_of` excluded BEFORE out-degree calc)
    /// 2. Hub degree normalization (`1 / deg(v)^0.6`) to stop high-degree hubs swallowing mass
    /// 3. Undirected/bidirectional propagation across heterogeneous Passage/Symbol/Entity/Claim nodes
    pub fn personalized_pagerank(
        &self,
        seeds: &[(NodeId, f32)],
        as_of_epoch: Option<i64>,
        alpha: f32,
        iterations: usize,
        top_k: usize,
    ) -> Vec<(NodeMeta, f32)> {
        let n = self.nodes.len();
        if n == 0 || seeds.is_empty() {
            return Vec::new();
        }

        // Build per-node valid outgoing adjacency view (respecting tombstones, delta, and as_of)
        // Use sparse delta index for O(1) lookup of added edges
        let mut delta_out: HashMap<NodeId, Vec<&CsrEdge>> = HashMap::new();
        let mut delta_in: HashMap<NodeId, Vec<(NodeId, &CsrEdge)>> = HashMap::new();
        for (src, edge) in &self.delta.added_edges {
            if edge.is_valid_at(as_of_epoch) {
                delta_out.entry(*src).or_default().push(edge);
                delta_in.entry(edge.dst).or_default().push((*src, edge));
            }
        }

        // Precompute valid degree & hub normalization weight `1 / deg(v)^0.6` ONCE before PPR loop
        let has_tombstones = !self.delta.tombstones.is_empty();
        let has_delta = !delta_out.is_empty();
        let mut deg = vec![0usize; n];
        for (u, _) in self.nodes.iter().enumerate().take(n) {
            let u_id = u as NodeId;
            let (base, slice) = self.frozen_csr.out_edges(u_id);
            for (offset, edge) in slice.iter().enumerate() {
                if (!has_tombstones || !self.delta.tombstones.contains(&(u_id, base + offset)))
                    && edge.is_valid_at(as_of_epoch)
                {
                    deg[u] += 1;
                    if (edge.dst as usize) < n {
                        deg[edge.dst as usize] += 1;
                    }
                }
            }
            if has_delta && let Some(added) = delta_out.get(&u_id) {
                for edge in added {
                    deg[u] += 1;
                    if (edge.dst as usize) < n {
                        deg[edge.dst as usize] += 1;
                    }
                }
            }
        }
        let hub_norm_table: Vec<f32> = deg
            .iter()
            .map(|&d| 1.0 / (d.max(1) as f32).powf(0.6))
            .collect();

        // Normalize personalization vector
        let mut teleport = vec![0.0f32; n];
        let mut seed_sum = 0.0f32;
        for &(id, w) in seeds {
            if (id as usize) < n && w > 0.0 {
                teleport[id as usize] += w;
                seed_sum += w;
            }
        }
        if seed_sum <= 1e-12 {
            return Vec::new();
        }
        for v in &mut teleport {
            *v /= seed_sum;
        }

        let mut scores = teleport.clone();
        let mut next = vec![0.0f32; n];
        let damp = (1.0 - alpha).clamp(0.05, 0.95);

        for _ in 0..iterations.max(1) {
            for i in 0..n {
                next[i] = alpha * teleport[i];
            }

            let mut dangling_mass = 0.0f32;
            for (u, &mass) in scores.iter().enumerate().take(n) {
                if mass <= 1e-9 {
                    continue;
                }
                let u_id = u as NodeId;

                // Collect valid neighbors (forward weight 1.0, reverse weight 0.65 for multi-hop bridges)
                let mut total_w = 0.0f32;
                let (base, out_slice) = self.frozen_csr.out_edges(u_id);
                for (offset, e) in out_slice.iter().enumerate() {
                    if (!has_tombstones || !self.delta.tombstones.contains(&(u_id, base + offset)))
                        && e.is_valid_at(as_of_epoch)
                        && (e.dst as usize) < n
                    {
                        total_w += e.weight.max(0.01) * hub_norm_table[e.dst as usize];
                    }
                }
                for &(src, g_idx) in self.frozen_csr.in_edges(u_id) {
                    if !has_tombstones || !self.delta.tombstones.contains(&(src, g_idx)) {
                        let e = &self.frozen_csr.edges[g_idx];
                        if e.is_valid_at(as_of_epoch) && (src as usize) < n {
                            total_w += e.weight.max(0.01) * 0.65 * hub_norm_table[src as usize];
                        }
                    }
                }
                if has_delta {
                    if let Some(added) = delta_out.get(&u_id) {
                        for e in added {
                            if (e.dst as usize) < n {
                                total_w += e.weight.max(0.01) * hub_norm_table[e.dst as usize];
                            }
                        }
                    }
                    if let Some(added_in) = delta_in.get(&u_id) {
                        for &(src, e) in added_in {
                            if (src as usize) < n {
                                total_w += e.weight.max(0.01) * 0.65 * hub_norm_table[src as usize];
                            }
                        }
                    }
                }

                if total_w <= 1e-12 {
                    dangling_mass += mass;
                    continue;
                }

                let scale = damp * mass / total_w;
                for (offset, e) in out_slice.iter().enumerate() {
                    if (!has_tombstones || !self.delta.tombstones.contains(&(u_id, base + offset)))
                        && e.is_valid_at(as_of_epoch)
                        && (e.dst as usize) < n
                    {
                        next[e.dst as usize] +=
                            scale * e.weight.max(0.01) * hub_norm_table[e.dst as usize];
                    }
                }
                for &(src, g_idx) in self.frozen_csr.in_edges(u_id) {
                    if !has_tombstones || !self.delta.tombstones.contains(&(src, g_idx)) {
                        let e = &self.frozen_csr.edges[g_idx];
                        if e.is_valid_at(as_of_epoch) && (src as usize) < n {
                            next[src as usize] +=
                                scale * e.weight.max(0.01) * 0.65 * hub_norm_table[src as usize];
                        }
                    }
                }
                if has_delta {
                    if let Some(added) = delta_out.get(&u_id) {
                        for e in added {
                            if (e.dst as usize) < n {
                                next[e.dst as usize] +=
                                    scale * e.weight.max(0.01) * hub_norm_table[e.dst as usize];
                            }
                        }
                    }
                    if let Some(added_in) = delta_in.get(&u_id) {
                        for &(src, e) in added_in {
                            if (src as usize) < n {
                                next[src as usize] += scale
                                    * e.weight.max(0.01)
                                    * 0.65
                                    * hub_norm_table[src as usize];
                            }
                        }
                    }
                }
            }

            if dangling_mass > 0.0 {
                let d = damp * dangling_mass;
                for i in 0..n {
                    next[i] += d * teleport[i];
                }
            }
            std::mem::swap(&mut scores, &mut next);
        }

        let mut ranked: Vec<(usize, f32)> = scores
            .into_iter()
            .enumerate()
            .filter(|&(_, s)| s > 1e-6)
            .collect();
        ranked.sort_by(|a, b| b.1.partial_cmp(&a.1).unwrap_or(std::cmp::Ordering::Equal));
        ranked.truncate(top_k);
        ranked
            .into_iter()
            .map(|(idx, score)| (self.nodes[idx].clone(), score))
            .collect()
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
        let sym_key = format!("sym:{key_or_path}");
        if let Some(id) = self.key_to_id.get(&sym_key) {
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
            mk_edge("doc:B", "doc:C", EdgeKind::Calls, None, "B"),
            mk_edge("doc:C", "doc:D", EdgeKind::ExtractedClaim, None, "C"),
            // Expired edge from A -> ExpiredNode (valid_until = 1000)
            mk_edge("doc:A", "doc:OLD", EdgeKind::Wikilink, Some(1000), "A"),
        ]);

        let snap = g.snapshot();
        let seed_a = snap.get_node_id("doc:A").unwrap();

        // Query at as_of = 2000: doc:OLD must be masked BEFORE PPR iteration!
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

        // Replace doc A's edges with A -> D (tombstones A->B and A->C)
        g.apply_doc_delta(
            "A",
            vec![mk_edge("doc:A", "doc:D", EdgeKind::Wikilink, None, "A")],
        );
        let snap = g.snapshot();
        let exp = snap.expand_hops(&["doc:A".into()], "out", &[], 1, None);
        assert_eq!(exp.edges.len(), 1);
        assert_eq!(exp.edges[0].dst, "doc:D");

        // Monotonic NodeId never reused
        assert!(snap.get_node_id("doc:D").unwrap() > id_b);

        // Compact clears delta cleanly while preserving live edges
        g.compact_now();
        let snap2 = g.snapshot();
        assert!(snap2.delta.is_empty());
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
        // Attach 40 spokes to Hub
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
        let res = snap.personalized_pagerank(&[(seed, 1.0)], None, 0.15, 20, 10);
        let specific_score = res.iter().find(|(m, _)| m.key == "doc:Specific").unwrap().1;
        let hub_score = res.iter().find(|(m, _)| m.key == "doc:Hub").unwrap().1;
        assert!(specific_score > hub_score);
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
        assert!(
            res.nodes.len() <= DEFAULT_EXPAND_MAX_NODES,
            "expected nodes <= {}, got {}",
            DEFAULT_EXPAND_MAX_NODES,
            res.nodes.len()
        );
        assert!(
            res.edges.len() <= DEFAULT_EXPAND_MAX_EDGES,
            "expected edges <= {}, got {}",
            DEFAULT_EXPAND_MAX_EDGES,
            res.edges.len()
        );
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
        // Add many public neighbors in frozen CSR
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

        // Also add live delta edges (both public and secret, both outgoing and incoming)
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

        // 1. Disallowed seed MUST be filtered out and never traversed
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

        // 2. Disallowed neighbors (in CSR & delta, out & in) MUST be excluded and never traversed through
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
        assert!(
            !node_keys.contains("doc:PublicBehindSecret"),
            "must NOT traverse through disallowed intermediate node"
        );
        for e in &filtered_res.edges {
            assert!(!e.src.contains("Secret") && !e.dst.contains("Secret"));
        }

        // 3. Strict custom max_nodes & max_edges caps across frozen CSR + delta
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
        let capped_node_keys: HashSet<&str> =
            capped_nodes.nodes.iter().map(|n| n.key.as_str()).collect();
        for e in &capped_nodes.edges {
            assert!(capped_node_keys.contains(e.src.as_str()));
            assert!(capped_node_keys.contains(e.dst.as_str()));
        }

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
        assert!(capped_edges.nodes.len() <= 5);

        // 4. Zero caps behave safely
        let zero_nodes = snap.expand_hops_filtered(
            &["doc:PublicSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                max_nodes: 0,
                max_edges: 10,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        assert!(zero_nodes.nodes.is_empty());
        assert!(zero_nodes.edges.is_empty());

        let zero_edges = snap.expand_hops_filtered(
            &["doc:PublicSeed".into()],
            &ExpandOptions {
                max_hops: 2,
                max_nodes: 10,
                max_edges: 0,
                ..Default::default()
            },
            allow_public,
            allow_all_edges,
        );
        assert_eq!(zero_edges.nodes.len(), 1);
        assert!(zero_edges.edges.is_empty());
    }

    #[test]
    fn expand_hops_filtered_enforces_allow_edge_and_has_live_edge_matching() {
        let g = LiveGraph::new(64);
        g.rebuild_from_edges(vec![
            GraphEdgeInput {
                src_key: "sym:run".into(),
                src_kind: NodeKind::Symbol,
                src_label: "run".into(),
                src_path: Some("repos/core/main.rs".into()),
                dst_key: "sym:public_helper".into(),
                dst_kind: NodeKind::Symbol,
                dst_label: "public_helper".into(),
                dst_path: None,
                kind: EdgeKind::Calls,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("repos/core/main.rs".into()),
            },
            GraphEdgeInput {
                src_key: "sym:run".into(),
                src_kind: NodeKind::Symbol,
                src_label: "run".into(),
                src_path: Some("repos/core/main.rs".into()),
                dst_key: "sym:unlock_hsm_master_key".into(),
                dst_kind: NodeKind::Symbol,
                dst_label: "unlock_hsm_master_key".into(),
                dst_path: None,
                kind: EdgeKind::Calls,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("secrets/creds.rs".into()),
            },
        ]);

        // Also add a delta edge from a private source and tombstone nothing yet
        g.apply_doc_delta(
            "secrets/delta.rs",
            vec![GraphEdgeInput {
                src_key: "sym:run".into(),
                src_kind: NodeKind::Symbol,
                src_label: "run".into(),
                src_path: Some("repos/core/main.rs".into()),
                dst_key: "sym:delta_secret_callee".into(),
                dst_kind: NodeKind::Symbol,
                dst_label: "delta_secret_callee".into(),
                dst_path: None,
                kind: EdgeKind::Calls,
                weight: 1.0,
                valid_from_epoch: None,
                valid_until_epoch: None,
                source_doc_path: Some("secrets/delta.rs".into()),
            }],
        );

        let snap = g.snapshot();
        let allow_non_secret_edge = |e: &CsrEdge| {
            !e.source_doc_path
                .as_deref()
                .is_some_and(|p| p.starts_with("secrets/"))
        };

        // Even when allow_node permits all `path: None` nodes, allow_edge MUST block secret source edges
        let res = snap.expand_hops_filtered(
            &["sym:run".into()],
            &ExpandOptions {
                max_hops: 1,
                ..Default::default()
            },
            |_| true,
            allow_non_secret_edge,
        );
        let keys: HashSet<&str> = res.nodes.iter().map(|n| n.key.as_str()).collect();
        assert!(keys.contains("sym:run"));
        assert!(keys.contains("sym:public_helper"));
        assert!(!keys.contains("sym:unlock_hsm_master_key"));
        assert!(!keys.contains("sym:delta_secret_callee"));

        let pub_id = snap.get_node_id("sym:public_helper").unwrap();
        let sec_id = snap.get_node_id("sym:unlock_hsm_master_key").unwrap();
        let delta_sec_id = snap.get_node_id("sym:delta_secret_callee").unwrap();
        assert!(snap.has_live_edge_matching(pub_id, allow_non_secret_edge));
        assert!(!snap.has_live_edge_matching(sec_id, allow_non_secret_edge));
        assert!(!snap.has_live_edge_matching(delta_sec_id, allow_non_secret_edge));

        // Tombstoning the public source edge makes `has_live_edge_matching` return false
        g.apply_doc_delta("repos/core/main.rs", Vec::new());
        let snap2 = g.snapshot();
        assert!(!snap2.has_live_edge_matching(pub_id, allow_non_secret_edge));
    }
}
