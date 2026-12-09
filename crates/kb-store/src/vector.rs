use kb_core::{KbError, KbResult};

/// Validate vector contains zero NaN/Inf values, truncate to Matryoshka dimension `target_dim`,
/// and L2 re-normalize to unit length.
pub fn mrl_truncate_and_normalize(raw: &[f32], target_dim: usize) -> KbResult<Vec<f32>> {
    if raw.is_empty() {
        return Err(KbError::BadRequest("empty embedding vector".to_string()));
    }
    for &v in raw {
        if !v.is_finite() {
            return Err(KbError::EmbedderNan);
        }
    }
    let dim = target_dim.min(raw.len());
    let slice = &raw[..dim];
    let norm_sq: f64 = slice.iter().map(|&x| (x as f64) * (x as f64)).sum();
    let norm = norm_sq.sqrt();
    if !norm.is_finite() || norm <= 1e-12 {
        return Ok(vec![0.0; dim]);
    }
    let inv = (1.0 / norm) as f32;
    Ok(slice.iter().map(|&x| x * inv).collect())
}

/// Quantize a unit-normalized f32 vector into signed `int8` (`[-127, 127]`) for fast shortlist scan.
pub fn quantize_i8(unit_vec: &[f32]) -> Vec<i8> {
    unit_vec
        .iter()
        .map(|&v| (v * 127.0).round().clamp(-127.0, 127.0) as i8)
        .collect()
}

/// Fast integer dot product for quantized unit vectors (auto-vectorized on Apple Silicon NEON).
#[inline]
pub fn dot_i8(a: &[i8], b: &[i8]) -> i32 {
    let n = a.len().min(b.len());
    let mut acc = 0i32;
    for i in 0..n {
        acc += (a[i] as i32) * (b[i] as i32);
    }
    acc
}

/// Exact cosine similarity between two f32 vectors (exact rescore on top-100 int8 shortlist).
#[inline]
pub fn cosine_f32(a: &[f32], b: &[f32]) -> f32 {
    let n = a.len().min(b.len());
    if n == 0 {
        return 0.0;
    }
    let mut dot = 0.0f32;
    let mut na = 0.0f32;
    let mut nb = 0.0f32;
    for i in 0..n {
        let x = a[i];
        let y = b[i];
        dot += x * y;
        na += x * x;
        nb += y * y;
    }
    let denom = (na * nb).sqrt();
    if denom <= 1e-12 {
        0.0
    } else {
        (dot / denom).clamp(-1.0, 1.0)
    }
}

pub fn encode_f32_blob(v: &[f32]) -> Vec<u8> {
    let mut out = Vec::with_capacity(v.len() * 4);
    for &x in v {
        out.extend_from_slice(&x.to_le_bytes());
    }
    out
}

pub fn decode_f32_blob(bytes: &[u8]) -> Vec<f32> {
    bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect()
}

pub fn encode_i8_blob(v: &[i8]) -> Vec<u8> {
    v.iter().map(|&x| x as u8).collect()
}

pub fn decode_i8_blob(bytes: &[u8]) -> Vec<i8> {
    bytes.iter().map(|&b| b as i8).collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rejects_nan_and_inf() {
        assert_eq!(
            mrl_truncate_and_normalize(&[0.1, f32::NAN, 0.2], 2)
                .unwrap_err()
                .code(),
            "EMBEDDER_NAN"
        );
        assert_eq!(
            mrl_truncate_and_normalize(&[f32::INFINITY, 0.2], 2)
                .unwrap_err()
                .code(),
            "EMBEDDER_NAN"
        );
    }

    #[test]
    fn mrl_truncates_renorms_and_quantizes_accurately() {
        let raw: Vec<f32> = (0..768).map(|i| ((i as f32) * 0.013).sin()).collect();
        let u512 = mrl_truncate_and_normalize(&raw, 512).unwrap();
        assert_eq!(u512.len(), 512);
        let norm: f32 = u512.iter().map(|x| x * x).sum::<f32>().sqrt();
        assert!((norm - 1.0).abs() < 1e-5);

        let q = quantize_i8(&u512);
        let self_sim = cosine_f32(&u512, &u512);
        assert!((self_sim - 1.0).abs() < 1e-5);
        assert!(dot_i8(&q, &q) > 15_000);
    }
}
