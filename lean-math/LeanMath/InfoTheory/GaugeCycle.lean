import Mathlib

/-!
DEV §2.2.141 / v66：跨边定帧的环一致性代数核。

每条边估到一个相对帧 $E_{ab}$（正交）。环积
$\Pi_{\rm cyc}=E_{ab}E_{bc}E_{ca}$ 在**全局重定帧** $E\mapsto QR$、
$R_i\mapsto QR_i$ 下不变：

- `edge_invariant`：$(QR_a)^\top(QR_b)=R_a^\top R_b$（$Q^\top Q=1$）⇒
  环积与整体规范 $Q$ 无关，所以"环不一致"是可观测的、与选哪个全局帧无关；
- `cycle_shift`：环积为 $1$ 时把一条边换成 $CE$，环积恰变成 $C$ ⇒
  单边故障**一定**在环上留下可检测的残差（大小等于该故障本身）。

边界：只给代数恒等式（不变性与故障位移）；不证树的不可辨识性、阈值标定、
噪声下的检测/定位概率、多故障组合或任何训练收益。
-/

open Matrix

namespace GaugeCycle

variable {d : Type*} [Fintype d] [DecidableEq d]

/-- 全局重定帧不改变边（也就不改变环积）。 -/
theorem edge_invariant (Ra Rb Q : Matrix d d ℝ) (hQ : Qᵀ * Q = 1) :
    (Q * Ra)ᵀ * (Q * Rb) = Raᵀ * Rb := by
  calc (Q * Ra)ᵀ * (Q * Rb) = Raᵀ * (Qᵀ * (Q * Rb)) := by
        rw [Matrix.transpose_mul, Matrix.mul_assoc]
    _ = Raᵀ * ((Qᵀ * Q) * Rb) := by rw [Matrix.mul_assoc]
    _ = Raᵀ * Rb := by rw [hQ, Matrix.one_mul]

/-- 单边故障 $E_1\mapsto CE_1$ 把环积从 $1$ 精确抬到 $C$。 -/
theorem cycle_shift (C E1 E2 E3 : Matrix d d ℝ) (h : E1 * (E2 * E3) = 1) :
    (C * E1) * (E2 * E3) = C := by
  rw [Matrix.mul_assoc, h, Matrix.mul_one]

end GaugeCycle
