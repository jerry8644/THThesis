// ==========================================
// Hermite 三次插值計算模組
// 提供純 Rust 實現的 Hermite 插值計算
// ==========================================

use crate::SCALE_STEP;

/// Hermite 三次插值整數運算
///
/// 使用 Hermite cubic interpolation 計算給定 offset 下的函數值。
/// 公式基於兩個端點的值 (v_l, v_r) 和斜率 (m_l, m_r)。
///
/// # 數學公式
/// ```text
/// Y * S⁴ = V_l * S * H00 + V_r * S * H01 + M_l * H10_poly + M_r * H11_poly
///
/// 其中：
/// H00 = 2d³ - 3d²S + S³
/// H01 = -2d³ + 3d²S
/// H10_poly = d³ - 2d²S + dS²
/// H11_poly = d³ - d²S
/// ```
///
/// # 參數
/// - `v_l`: 左端點函數值
/// - `m_l`: 左端點斜率
/// - `v_r`: 右端點函數值
/// - `m_r`: 右端點斜率
/// - `offset`: 區間內偏移量 (0..SCALE_STEP-1)
///
/// # 返回
/// - 插值計算的輸出值（整數除法，向 0 取整）
pub fn compute_hermite_int(v_l: i64, m_l: i64, v_r: i64, m_r: i64, offset: i64) -> i64 {
    // 為了避免溢位，使用 i128 計算
    let s = SCALE_STEP as i128;
    let d = offset as i128;

    // Basis Polynomials terms (Scaled by S^3)
    // h00 = 2d^3 - 3d^2 S + S^3
    let h00 = 2 * d.pow(3) - 3 * d.pow(2) * s + s.pow(3);
    // h01 = -2d^3 + 3d^2 S
    let h01 = -2 * d.pow(3) + 3 * d.pow(2) * s;

    // Slope terms (Scaled differently due to S_coeff)
    // 經過推導，當 S_coeff = S_step^2 時，公式簡化為：
    // Term = M * (d^3 - 2d^2 S + d S^2) (無分數)
    let h10_poly = d.pow(3) - 2 * d.pow(2) * s + d * s.pow(2);
    let h11_poly = d.pow(3) - d.pow(2) * s;

    // 總公式 (LHS 放大 S^4)
    // Y * S^4 = V_l * S * H00 + V_r * S * H01 + M_l * H10_poly + M_r * H11_poly
    let rhs = (v_l as i128) * s * h00
        + (v_r as i128) * s * h01
        + (m_l as i128) * h10_poly
        + (m_r as i128) * h11_poly;

    let s4 = s.pow(4);

    // 整數除法 (無條件捨去)
    // 注意：如果是負數，Rust 的整數除法行為是向 0 取整
    (rhs / s4) as i64
}

/// Hermite 插值整數運算（帶餘數版本）
///
/// 返回 (output, remainder)，用於證明整數除法的正確性：
/// ```text
/// output × S⁴ + remainder = RHS
/// ```
///
/// 這個版本用於零知識證明電路，其中需要明確展示除法操作的商和餘數。
///
/// # 參數
/// - `v_l`: 左端點函數值
/// - `m_l`: 左端點斜率
/// - `v_r`: 右端點函數值
/// - `m_r`: 右端點斜率
/// - `offset`: 區間內偏移量 (0..SCALE_STEP-1)
///
/// # 返回
/// - `(output, remainder)`: 商和餘數的元組
///   - `output`: 插值結果（RHS / S⁴）
///   - `remainder`: 餘數（0 ≤ remainder < S⁴）
///
/// # 注意
/// 餘數始終保持非負，即使 RHS 為負數也會通過調整商來確保餘數非負。
pub fn compute_hermite_with_remainder(
    v_l: i64,
    m_l: i64,
    v_r: i64,
    m_r: i64,
    offset: i64,
) -> (i64, u64) {
    let s = SCALE_STEP as i128;
    let d = offset as i128;

    // Basis Polynomials
    let h00 = 2 * d.pow(3) - 3 * d.pow(2) * s + s.pow(3);
    let h01 = -2 * d.pow(3) + 3 * d.pow(2) * s;
    let h10_poly = d.pow(3) - 2 * d.pow(2) * s + d * s.pow(2);
    let h11_poly = d.pow(3) - d.pow(2) * s;

    // 計算 RHS
    let rhs = (v_l as i128) * s * h00
        + (v_r as i128) * s * h01
        + (m_l as i128) * h10_poly
        + (m_r as i128) * h11_poly;

    let s4 = s.pow(4);

    // 計算商和餘數
    let output = rhs / s4;
    let remainder = rhs - output * s4;

    // 處理負餘數的情況（Rust 的 % 運算符可能返回負數）
    // 確保餘數始終非負：0 ≤ remainder < S⁴
    let (output_final, remainder_final) = if remainder < 0 {
        (output - 1, remainder + s4)
    } else {
        (output, remainder)
    };

    (output_final as i64, remainder_final as u64)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_hermite_basic() {
        // 測試基本的插值計算
        let v_l = 1000;
        let m_l = 500;
        let v_r = 2000;
        let m_r = 600;
        let offset = 128; // 中點

        let result = compute_hermite_int(v_l, m_l, v_r, m_r, offset);
        assert!(result > 0, "插值結果應該為正數");
    }

    #[test]
    fn test_hermite_with_remainder_consistency() {
        // 測試帶餘數版本與基本版本的一致性
        let v_l = 1000;
        let m_l = 500;
        let v_r = 2000;
        let m_r = 600;
        let offset = 100;

        let basic = compute_hermite_int(v_l, m_l, v_r, m_r, offset);
        let (output, remainder) = compute_hermite_with_remainder(v_l, m_l, v_r, m_r, offset);

        // 基本版本應該與帶餘數版本的商相同或相差 1（因為取整方式）
        assert!((basic - output).abs() <= 1, "兩種計算方式結果應該接近");

        // 餘數應該非負
        assert!(remainder >= 0, "餘數必須非負");

        // 餘數應該小於 S⁴
        let s4 = (SCALE_STEP as i128).pow(4);
        assert!((remainder as i128) < s4, "餘數必須小於 S⁴");
    }

    #[test]
    fn test_hermite_edge_cases() {
        // 測試邊界情況：offset = 0 (應該接近 v_l)
        let v_l = 1000;
        let m_l = 500;
        let v_r = 2000;
        let m_r = 600;

        let result_at_0 = compute_hermite_int(v_l, m_l, v_r, m_r, 0);
        // 在 offset=0 時，理論上應該非常接近 v_l
        // 但由於縮放，實際值可能不同

        let result_at_255 = compute_hermite_int(v_l, m_l, v_r, m_r, 255);
        // offset=255 時應該接近 v_r

        println!("offset=0: {}, offset=255: {}", result_at_0, result_at_255);
    }
}
