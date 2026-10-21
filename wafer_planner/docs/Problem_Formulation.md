# 第三章：系統建模與問題定義 (System Modeling and Problem Formulation)

本章旨在為全篇論文建立嚴謹的數學與物理基石。研究對象為晶圓廠（半導體廠）內負責搬運的差速自主移動機器人（Autonomous Mobile Robot, AMR）。本章首先從學術文獻視野出發，以直觀與形式化兼具的語句剖析欲解決之核心問題，隨後依序推導二階狀態轉換方程式、執行器與控制變化率（jerk）邊界、禁止倒車條件、防側滑動力學條件、幾何無碰撞空間，最終將整體目標形式化為一具備「終端強制完全靜止」特性的連續時間約束最佳控制問題（Constrained Optimal Control Problem, OCP）。

---

## 3.1 問題概述與研究範疇 (Problem Overview and Scope)

### 3.1.1 現有文獻探討之問題範疇 (Scope in Current Literature)

在自主移動機器人運動規劃領域中，多數傳統文獻（如經典 A*、RRT* 或動態窗口法 DWA）通常將載具簡化為二維工作空間中的一階質點或一階運動學單輪模型（Unicycle Model），並以幾何最短路徑或角速度可達性為主要規劃目標。在此類簡化設定下，文獻主要聚焦於靜態障礙物幾何避障，往往忽略了真實硬體執行器之加加速度（Jerk）衝擊、過彎側滑動力學極限，以及到達終點時的精確速度歸零要求。

### 3.1.2 本研究欲解決之核心問題 (Intuitive Problem Statement)

用直觀的語言陳述，本研究欲解決之核心問題為：在晶圓廠狹窄、充滿不規則幾何障礙物的通道中，指揮一台具備物理慣性與二階動力限制的差速搬運機器人，以平滑且盡量短的時間抵達目標位姿；行駛過程中絕對不發生車體側滑與碰撞，加加速度（jerk）不超過設定上限、不倒車、路徑不過度曲折，且抵達目的地時必須精確煞停並對齊目標航向。

晶圓廠搬運之所以需要上述運動品質要求，是因為搬運過程中的衝擊與振動會使晶圓產生顆粒、在晶圓盒內位移（wafer walking），甚至因共振而破裂；文獻指出晶圓的固有頻率約在 16–18 Hz 與 41–50 Hz。另一方面，據我們所知，現行 SEMI 標準並未規定搬運加速度或 jerk 的數值上限。因此本研究將 jerk 上限與摩擦係數視為**設計參數**，並以敏感度分析呈現其影響，而非宣稱符合特定標準。

### 3.1.3 本問題與現有文獻之核心差異 (Key Differences and Gaps)

相較於現有文獻之問題表述，本研究在問題定義上具備以下四項本質差異：

1. **二階加速度控制，且控制變化率（jerk）有界**：現有研究多數直接輸出速度指令 $\mathbf{u} = [v, \omega]^T$，容易導致速度階躍跳變；本研究將控制量定義為加速度向量 $\mathbf{u} = [a, \alpha]^T$，並進一步限制其時間導數 $\dot{\mathbf{u}} = [\dot{a}, \dot{\alpha}]^T$（即 jerk）的上下界，使加速度連續、避免力矩瞬態跳變。狀態空間仍維持五維。
2. **導入橫向摩擦力學之動態防側滑約束**：傳統規劃問題僅限制線速度與角速度之獨立上下界；本研究由輪胎橫向摩擦極限推導出速度與角速度之雙曲耦合極限，防止過彎側滑。
3. **施加嚴格之終端完全靜止邊界條件**：普遍規劃文獻僅約束終端幾何座標 $(p_x, p_y, \theta)$，忽視終端動態；本研究強制約束終端線速度、角速度與加速度皆為零，並要求航向對齊，消除慣性衝過頭之風險。
4. **晶圓搬運之運動品質要求**：禁止倒車（$v \ge 0$），並將路徑曲折程度納入目標函數，使機器人的行為平順且可預測。

本章所使用之主要數學符號與物理量彙整如表 3.1 所示。

表 3.1：符號與物理量定義對照表 (Nomenclature)

| 符號類別             | 數學符號                                                              | 物理意義與定義                                      | 單位                    |
| :------------------- | :-------------------------------------------------------------------- | :-------------------------------------------------- | :---------------------- |
| **狀態變數**   | $\mathbf{x}(t)$                                                     | 系統五維狀態向量$[p_x, p_y, \theta, v, \omega]^T$ | -                       |
|                      | $p_x(t), p_y(t)$                                                    | 機器人在全域慣性座標系下之平面位置                  | $\text{m}$            |
|                      | $\theta(t)$                                                         | 車體相對於全域慣性軸之航向角（Heading Angle）       | $\text{rad}$          |
|                      | $v(t)$                                                              | 車體局部座標系縱向線速度                            | $\text{m/s}$          |
|                      | $\omega(t)$                                                         | 車體旋轉角速度                                      | $\text{rad/s}$        |
| **控制變數**   | $\mathbf{u}(t)$                                                     | 系統二維加速度控制向量$[a, \alpha]^T$             | -                       |
|                      | $a(t)$                                                              | 縱向線加速度                                        | $\text{m/s}^2$        |
|                      | $\alpha(t)$                                                         | 轉向角加速度                                        | $\text{rad/s}^2$      |
| **控制變化率** | $\dot{a}(t), \dot{\alpha}(t)$                                       | 線、角加加速度（jerk）                              | $\text{m/s}^3$、$\text{rad/s}^3$ |
|                      | $j_{a,\max}, j_{\alpha,\max}$                                       | 線、角 jerk 上限（設計參數）                        | $\text{m/s}^3$、$\text{rad/s}^3$ |
| **終端公差**   | $\epsilon_p, \epsilon_\theta$                                       | 終端位置與航向容許誤差                              | $\text{m}$、$\text{rad}$ |
| **物理與幾何** | $L, W$                                                              | 機器人矩形包絡之長度與輪距寬度                      | $\text{m}$            |
|                      | $m$                                                                 | 機器人總質量                                        | $\text{kg}$           |
|                      | $\mu$                                                               | 輪胎與地面之橫向摩擦係數                            | -                     |
|                      | $g$                                 | 地球重力加速度常數 ($9.81$) | $\text{m/s}^2$                                    |                         |
|                      | $\mathcal{W}_{\text{obs}}$                                          | 二維工作空間中靜態障礙物佔據區域                    | -                       |
|                      | $d_{\text{safe}}$                                                   | 車體與障礙物幾何邊界之最小安全防護裕度              | $\text{m}$            |

---

## 3.2 系統狀態轉換與運動學模型 (System State Transition and Kinematics)

本研究將差速 AMR 視為一受控連續動態系統。給定時間 $t \in [0, T]$ 之系統狀態 $\mathbf{x}(t)$ 與控制輸入向量 $\mathbf{u}(t)$，其連續時間狀態轉換方程式（State Transition Equation）定義為：

$$
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)) \tag{3.1}
$$

其中 $\mathbf{f}: \mathcal{X} \times \mathcal{U} \to \mathbb{R}^5$ 為非線性動態轉換映射函數。在演算法之離散圖搜尋中，式 (3.1) 透過微元積分將轉換為離散狀態推進關係 $\mathbf{x}_{k+1} = \mathbf{f}_d(\mathbf{x}_k, \mathbf{u}_k, \Delta t)$。

### 3.2.1 控制空間與狀態空間定義 (Control and State Space Definition)

為消除軌跡中速度突變對電機產生的衝擊，本研究將系統控制向量 $\mathbf{u}(t)$ 定義於二階加速度層級：

$$
\mathbf{u}(t) = \begin{bmatrix} a(t) \\ \alpha(t) \end{bmatrix} \in \mathcal{U} \subset \mathbb{R}^2 \tag{3.2}
$$

式 (3.2) 中，$a(t) \in \mathbb{R}$ 代表車體縱向線加速度，$\alpha(t) \in \mathbb{R}$ 代表旋轉角加速度，$\mathcal{U}$ 為緊緻容許控制空間。

為了完全表達二階受控系統的運動歷程，系統狀態必須涵蓋位置與速度維度，形成一 **5 自由度連續狀態空間 (5D State Space)** $\mathcal{X}$：

$$
\mathbf{x}(t) = \begin{bmatrix} p_x(t) \\ p_y(t) \\ \theta(t) \\ v(t) \\ \omega(t) \end{bmatrix} \in \mathcal{X} \subset \mathbb{R}^5 \tag{3.3}
$$

在式 (3.3) 中，$(p_x, p_y) \in \mathbb{R}^2$ 表示慣性座標系下之幾何中心座標，$\theta \in [-\pi, \pi)$ 為車體朝向角，$v \in \mathbb{R}$ 為瞬時線速度，$\omega \in \mathbb{R}$ 為瞬時角速度。

### 3.2.2 狀態轉換函數與非完整約束 (State Transition Function and Non-holonomic Constraints)

差速底盤採用雙主動驅動輪結構，在輪胎無側向滑移的理想純滾動物理假設下，車體在垂直於瞬時運動前進方向之速度分量恆為零，即滿足 Pfaffian 非完整約束（Non-holonomic Constraint）：

$$
-\dot{p}_x(t) \sin\theta(t) + \dot{p}_y(t) \cos\theta(t) = 0 \tag{3.4}
$$

結合式 (3.4) 之非完整幾何約束與式 (3.2) 之加速度控制量，式 (3.1) 所敘述之完整系統狀態轉換函數展開為如下五維一階常微分方程組：

$$
\dot{\mathbf{x}}(t) = \begin{bmatrix}
\dot{p}_x(t) \\
\dot{p}_y(t) \\
\dot{\theta}(t) \\
\dot{v}(t) \\
\dot{\omega}(t)
\end{bmatrix} = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)) = \begin{bmatrix}
v(t) \cos\theta(t) \\
v(t) \sin\theta(t) \\
\omega(t) \\
a(t) \\
\alpha(t)
\end{bmatrix} \tag{3.5}
$$

式 (3.5) 保證速度 $v, \omega$ 為加速度的積分，因此在時間域上連續。但若加速度本身允許跳變（例如分段常數），位置軌跡只具備 $C^1$ 連續性。本研究另於 3.3.1 節限制控制變化率（jerk）有界，使加速度連續，位置軌跡因而具備 $C^2$ 連續性。jerk 有界是對控制函數 $\mathbf{u}(t)$ 本身的限制，不改變五維狀態空間的定義。

---

## 3.3 系統邊界與物理安全約束 (System Bounds and Physical Safety Constraints)

機器人實際於實體世界行駛時，狀態向量與控制向量必須符合底盤執行器與車身穩定性極限。

### 3.3.1 執行器性能邊界 (Actuator Performance Bounds)

受限於車載驅動電機之最大額定扭矩、減速齒輪箱傳動極限以及動力電池最大放電倍率，控制加速度與行駛速度存在嚴格飽和邊界：

$$
\mathcal{U} = \left\{ \mathbf{u} = \begin{bmatrix} a \\ \alpha \end{bmatrix} \;\middle|\; -a_{\max} \le a \le a_{\max}, \; -\alpha_{\max} \le \alpha \le \alpha_{\max} \right\} \tag{3.6}
$$

$$
\mathcal{X}_{\text{bound}} = \left\{ \mathbf{x} \in \mathcal{X} \;\middle|\; v_{\min} \le v \le v_{\max}, \; -\omega_{\max} \le \omega \le \omega_{\max} \right\} \tag{3.7}
$$

式 (3.6) 中之 $a_{\max} > 0$ 與 $\alpha_{\max} > 0$ 分別為最大容許線加速度與角加速度。式 (3.7) 中之 $v_{\max} > 0$ 代表前進最高巡航速度，$\omega_{\max} > 0$ 為最大轉向角速度。

**控制變化率（jerk）邊界**：為避免加速度瞬間跳變對晶圓與載具造成衝擊，本研究進一步限制控制量的時間導數：

$$
|\dot{a}(t)| \le j_{a,\max}, \qquad |\dot{\alpha}(t)| \le j_{\alpha,\max} \tag{3.6b}
$$

式 (3.6b) 是對控制函數 $\mathbf{u}(t)$ 的約束，狀態空間仍為式 (3.3) 之五維。$j_{a,\max}$ 與 $j_{\alpha,\max}$ 為設計參數（見 3.1.2 節）；第五章以 $j_{a,\max} = 2\ \text{m/s}^3$、$j_{\alpha,\max} = 4\ \text{rad/s}^3$ 為主要設定，並做敏感度分析。

**禁止倒車**：晶圓廠通道中的倒車屬於不可預測、且感測覆蓋較差的行為，因此本研究令

$$
v_{\min} = 0 \tag{3.7b}
$$

即 $v(t) \ge 0$。若任務需要脫離死路，可放寬為 $v_{\min} < 0$，並以倒車懲罰取代此硬約束。

### 3.3.2 過彎橫向防側滑約束推導 (Lateral Slip Prevention)

當差速移動機器人以較高速度通過彎道時，車體質心須由輪胎與地面間之橫向摩擦力提供向心力。若所需向心力超過輪胎所能提供之最大靜摩擦力，車體將發生橫向側滑（Lateral Skid），導致實際軌跡偏離規劃路徑並可能引發碰撞。

設機器人整體質量為 $m$，輪胎與地面之橫向摩擦係數為 $\mu$，重力加速度為 $g$。當載具以線速度 $v$ 與角速度 $\omega$ 進行轉彎時，車體質心處所承受之向心加速度 $a_c$ 為：

$$
a_c(t) = |v(t) \cdot \omega(t)| \tag{3.8}
$$

維持此圓周運動所需之橫向向心力 $F_c$ 為：

$$
F_c(t) = m a_c(t) = m |v(t) \cdot \omega(t)| \tag{3.9}
$$

依據庫倫摩擦定律（Coulomb Friction Model），輪胎所能提供之橫向摩擦力上限正比於地面正向力：

$$
F_{f,\max} = \mu N \tag{3.10}
$$

於水平工作面上（假設 3.6.3-1），地面正向力等於整車重力：

$$
N = m g \tag{3.11}
$$

為使車輪於過彎時不發生橫向滑移，所需向心力不得超過最大摩擦力，即式 (3.9) 必須小於或等於式 (3.10)：

$$
m |v(t) \cdot \omega(t)| \le \mu m g \tag{3.12}
$$

由式 (3.12) 兩端消去質量 $m$，可得向心加速度之臨界安全上限 $a_{c,\max}$：

$$
a_c(t) = |v(t) \cdot \omega(t)| \le a_{c,\max} \triangleq \mu g \tag{3.13}
$$

式 (3.13) 表明線速度與角速度在動力學層面上存在雙曲耦合約束。結合式 (3.7) 與式 (3.13)，滿足物理動態可行性之合法狀態集合定義為：

$$
\mathcal{X}_{\text{valid}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{bound}} \;\middle|\; |v \cdot \omega| \le \mu g \right\} \tag{3.14}
$$

**註 3.1（側滑先於側翻）**：由橫向力矩平衡可得側翻臨界為（$h_{\text{cg}}$ 為質心高度） $a_c \le g \cdot W / (2 h_{\text{cg}})$。當 $\mu < W / (2 h_{\text{cg}})$ 時，側滑必先於側翻發生，故側滑約束 (3.13) 為主導（binding）約束。以 Clearpath Jackal 為例（$W = 0.43\,\text{m}$、$h_{\text{cg}} \approx 0.125\,\text{m}$），側翻臨界約為 $16.9\,\text{m/s}^2$，已超過速度上下界所允許之最大 $|v \omega| = v_{\max}\omega_{\max} = 8.0\,\text{m/s}^2$，故側翻約束於本平台恆不作用；反之取 $\mu = 0.6$ 時 $\mu g \approx 5.89\,\text{m/s}^2 < 8.0\,\text{m/s}^2$，側滑約束確實會裁切可行狀態空間。$\mu$ 之實際數值將於第五章依實驗路面量測或保守取值（待補摩擦係數之文獻依據）；實作上另乘以 0.98 的安全係數。

---

## 3.4 環境幾何與無碰撞約束 (Footprint and Collision-Free Space)

### 3.4.1 車體幾何足跡 (Footprint Representation)

移動機器人具備實體物理尺寸，不可視為質點。在二維工作空間中，車體底盤外廓以長度為 $L$、寬度為 $W$ 之矩形多邊形進行保守幾何包絡。在以幾何中心為原點之車體本體座標系 $\{B\}$ 下，車身佔據點集 $\mathcal{A}_B$ 定義為：

$$
\mathcal{A}_B = \left\{ \begin{bmatrix} q_x \\ q_y \end{bmatrix} \in \mathbb{R}^2 \;\middle|\; -\frac{L}{2} \le q_x \le \frac{L}{2}, \; -\frac{W}{2} \le q_y \le \frac{W}{2} \right\} \tag{3.15}
$$

當機器人處於全域狀態 $\mathbf{x} = [p_x, p_y, \theta, v, \omega]^T$ 時，透過特殊歐氏群 $\mathrm{SE}(2)$ 平移與旋轉剛體變換，車體在全域工作空間 $\mathcal{W} \subset \mathbb{R}^2$ 中所覆蓋之實體幾何區域 $\mathcal{A}(\mathbf{x})$ 表示為：

$$
\mathcal{A}(\mathbf{x}) = \left\{ \begin{bmatrix} p_x \\ p_y \end{bmatrix} + \mathbf{R}(\theta) \mathbf{q} \;\middle|\; \mathbf{q} \in \mathcal{A}_B \right\}, \quad \mathbf{R}(\theta) = \begin{bmatrix} \cos\theta & -\sin\theta \\ \sin\theta & \cos\theta \end{bmatrix} \tag{3.16}
$$

### 3.4.2 幾何無碰撞空間與邊界約束 (Geometric Collision-Free Formulation)

設二維工作空間 $\mathcal{W} \subset \mathbb{R}^2$ 包含靜態障礙物佔據區域 $\mathcal{W}_{\text{obs}} \subset \mathcal{W}$，自由通行空間記為 $\mathcal{W}_{\text{free}} = \mathcal{W} \setminus \mathcal{W}_{\text{obs}}$。車體處於位姿 $\mathbf{x}$ 時，與環境不發生實體碰撞的根本幾何條件為車體佔據區域與障礙物佔據區域互不相交：

$$
\mathcal{A}(\mathbf{x}) \cap \mathcal{W}_{\text{obs}} = \emptyset \tag{3.17}
$$

為了在實際運動規劃中提供充足的控制誤差容許度，定義車體足跡 $\mathcal{A}(\mathbf{x})$ 與障礙物集合 $\mathcal{W}_{\text{obs}}$ 之間的歐式集合距離函數 $\operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}})$：

$$
\operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) \triangleq \min_{\mathbf{q} \in \mathcal{A}(\mathbf{x}), \, \mathbf{p}_{\text{obs}} \in \mathcal{W}_{\text{obs}}} \|\mathbf{q} - \mathbf{p}_{\text{obs}}\|_2 \tag{3.18}
$$

給定預設之正安全邊距裕度 $d_{\text{safe}} \ge 0$，車體在空間中完全滿足幾何安全避障之充要條件為式 (3.18) 大於安全裕度：

$$
\operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) > d_{\text{safe}} \tag{3.19}
$$

據此，結合式 (3.14) 與式 (3.19)，定義系統之空間無碰撞合法狀態集合 $\mathcal{X}_{\text{free}}$：

$$
\mathcal{X}_{\text{free}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{valid}} \;\middle|\; \operatorname{dist}(\mathcal{A}(\mathbf{x}), \mathcal{W}_{\text{obs}}) > d_{\text{safe}} \right\} \tag{3.20}
$$

**註 3.2**：式 (3.18) 與式 (3.19) 建立了嚴謹之連續空間集合距離理論模型。在數值計算上，若直接對複雜不規則多邊形障礙物執行點集距離計算，將面臨極高之時間開銷。為此，第四章將利用離散符號距離場（Signed Distance Field, SDF）結合 GPU 紋理記憶體（Texture Memory）做常數時間 $O(1)$ 查詢。

**註 3.3（連續時間條件的離散驗證）**：式 (3.19) 要求**所有** $t \in [0, T]$ 皆成立。若只在離散時刻 $t_k$ 檢查，相鄰時刻之間仍可能碰撞；實驗中發現，只檢查狀態點的既有管線有約 20% 的軌跡在相鄰狀態點之間發生碰撞。因此本研究對最終輸出之軌跡另做連續驗證：沿軌跡插值，使車體上任一點在相鄰兩次檢查之間的位移（含旋轉造成的角點位移 $r \cdot \Delta\theta$）不超過 1 cm，並以矩形對方塊的精確相交測試判斷。未通過驗證的軌跡不輸出，而是加大安全邊距 $d_{\text{safe}}$（0.05 → 0.10 → 0.15 m）重新求解。

---

## 3.5 具備終端靜止之約束最佳控制問題 (Constrained OCP with Zero Terminal Velocity)

### 3.5.1 邊界條件設定 (Boundary Conditions)

在自主導航任務中，機器人由指定初始狀態出發，抵達目的地時必須精確停煞在目標位姿，不得帶有殘餘速度衝出目標點。

1. **初始狀態條件**：

$$
\mathbf{x}(0) = \mathbf{x}_{\text{start}} = \begin{bmatrix} p_{x,0} \\ p_{y,0} \\ \theta_0 \\ v_0 \\ \omega_0 \end{bmatrix} \in \mathcal{X}_{\text{free}} \tag{3.21}
$$

2. **終端完全靜止集合**：給定目標平面位置 $\mathbf{p}_{\text{goal}} = [p_{x,g}, p_{y,g}]^T$ 與目標航向角 $\theta_{\text{goal}}$，定義容許終端集合 $\mathcal{X}_{\text{goal}} \subset \mathcal{X}_{\text{free}}$ 為：

$$
\mathcal{X}_{\text{goal}} = \left\{ \mathbf{x} \in \mathcal{X}_{\text{free}} \;\middle|\; \begin{aligned}
&\| \begin{bmatrix} p_x \\ p_y \end{bmatrix} - \mathbf{p}_{\text{goal}} \|_2 \le \epsilon_p, \\
&|\mathrm{wrap}(\theta - \theta_{\text{goal}})| \le \epsilon_\theta, \\
&v = 0, \; \omega = 0, \\
&a = 0, \; \alpha = 0
\end{aligned} \right\} \tag{3.22}
$$

式 (3.22) 中，$\epsilon_p > 0$ 與 $\epsilon_\theta > 0$ 分別為終端位置與角度之容許公差（本研究取 $\epsilon_p = 0.2\ \text{m}$、$\epsilon_\theta = 0.1\ \text{rad}$），$\mathrm{wrap}(\cdot) \in [-\pi, \pi)$ 為角度週期差映射函數。式 (3.22) 保證載具抵達目標時縱向速度與自轉角速度同時歸零。由於 jerk 有界（式 3.6b），加速度無法瞬間歸零；若終端加速度不為零，下一瞬間速度即會偏離零，因此終端加速度亦須為零，才能真正「停住」。

### 3.5.2 最佳化目標泛函 (Cost Functional)

規劃器之目標在於權衡**行駛時間 (Time Optimality)**、**控制能量消耗 (Energy Efficiency)**、**加加速度平滑性 (Jerk Penalty)** 與**路徑曲折程度 (Tortuosity)**。系統總目標泛函定義為：

$$
J(\mathbf{x}(\cdot), \mathbf{u}(\cdot), T) = \int_0^T \mathcal{L}(\mathbf{x}(t), \mathbf{u}(t), \dot{\mathbf{u}}(t)) \, dt \tag{3.23}
$$

其中瞬時成本函數（Running Cost）$\mathcal{L}$ 定義為：

$$
\mathcal{L}(\mathbf{x}(t), \mathbf{u}(t), \dot{\mathbf{u}}(t)) = w_t + \mathbf{u}(t)^T \mathbf{R} \mathbf{u}(t) + w_{\text{jerk}} \|\dot{\mathbf{u}}(t)\|^2 + w_\omega \, \omega(t)^2 \tag{3.24}
$$

式 (3.24) 各項定義如下：

* $w_t > 0$ 為時間權重常數，促使規劃器以最短時間完成任務；
* $\mathbf{u}(t)^T \mathbf{R} \mathbf{u}(t) = r_a a(t)^2 + r_\alpha \alpha(t)^2$ 為加速度二次懲罰項（$r_a, r_\alpha > 0$），用於抑制劇烈加減速；
* $w_{\text{jerk}} \|\dot{\mathbf{u}}(t)\|^2 = w_{\text{jerk}} (\dot{a}(t)^2 + \dot{\alpha}(t)^2)$ 為加加速度懲罰項（$w_{\text{jerk}} \ge 0$），在式 (3.6b) 的硬上限之內進一步提升平滑度；
* $w_\omega \, \omega(t)^2$ 為轉向懲罰項（$w_\omega \ge 0$），作為路徑曲折度的代理，抑制不必要的蛇行。

評估時另以曲折度 $\tau = \text{路徑長} / \|\mathbf{p}(T) - \mathbf{p}(0)\|$ 作為品質指標。

### 3.5.3 總體約束最佳控制問題形式化 (Overall Constrained OCP Formulation)

綜合式 (3.5)、式 (3.6)、式 (3.6b)、式 (3.7)、式 (3.7b)、式 (3.13)、式 (3.19)、式 (3.21)、式 (3.22)、式 (3.23) 以及式 (3.24)，本研究所要解決之高維度非凸軌跡最佳規劃問題，形式化為下列連續時間約束最佳控制問題：

$$
\min_{\mathbf{u}(\cdot), T} \quad J = \int_0^T \left[ w_t + r_a a(t)^2 + r_\alpha \alpha(t)^2 + w_{\text{jerk}} \left( \dot{a}(t)^2 + \dot{\alpha}(t)^2 \right) + w_\omega \, \omega(t)^2 \right] dt \tag{3.25}
$$

$$
\text{subject to:} \quad \begin{cases}
\mathbf{x}(0) = \mathbf{x}_{\text{start}}, & \text{(初始邊界條件，見式 (3.21))} \\
\mathbf{x}(T) \in \mathcal{X}_{\text{goal}} \quad (v(T) = \omega(T) = 0, \; a(T) = \alpha(T) = 0), & \text{(終端完全靜止條件，見式 (3.22))} \\
\dot{\mathbf{x}}(t) = \mathbf{f}(\mathbf{x}(t), \mathbf{u}(t)), \quad \forall t \in [0, T], & \text{(二階狀態轉換微分方程，見式 (3.5))} \\
\operatorname{dist}(\mathcal{A}(\mathbf{x}(t)), \mathcal{W}_{\text{obs}}) > d_{\text{safe}}, \quad \forall t \in [0, T], & \text{(空間無碰撞幾何約束，見式 (3.19))} \\
-a_{\max} \le a(t) \le a_{\max}, \quad \forall t \in [0, T], & \text{(線加速度執行器極限，見式 (3.6))} \\
-\alpha_{\max} \le \alpha(t) \le \alpha_{\max}, \quad \forall t \in [0, T], & \text{(角加速度執行器極限，見式 (3.6))} \\
|\dot{a}(t)| \le j_{a,\max}, \;\; |\dot{\alpha}(t)| \le j_{\alpha,\max}, \quad \forall t \in [0, T], & \text{(jerk 上限，見式 (3.6b))} \\
0 \le v(t) \le v_{\max}, \quad \forall t \in [0, T], & \text{(禁止倒車與速度上限，見式 (3.7)、(3.7b))} \\
-\omega_{\max} \le \omega(t) \le \omega_{\max}, \quad \forall t \in [0, T], & \text{(自轉角速度極限，見式 (3.7))} \\
|v(t) \cdot \omega(t)| \le \mu g, \quad \forall t \in [0, T]. & \text{(動態橫向防側滑約束，見式 (3.13))}
\end{cases} \tag{3.26}
$$

---

## 3.6 模型特性、限制與研究假設 (Model Characteristics, Limitations, and Assumptions)

### 3.6.1 模型優點與缺點 (Pros and Cons)

**優點 (Pros)**：

1. **極高的物理保真度 (High Physical Fidelity)**：透過建立二階狀態轉換模型、以加速度控制並限制 jerk，保證規劃所得軌跡具備 $C^2$ 連續性，消除速度與加速度不連續引起的機械衝擊。
2. **內建主動動態安全性 (Built-in Active Safety)**：將輪胎橫向摩擦極限之向心加速度約束內嵌於最佳化問題中，在高速激進運動與狹窄障礙物迴避時兼具動力學與幾何安全性。
3. **終端精確靜止保證 (Exact Terminal Zero-Velocity Stop)**：式 (3.22) 強制約束終端速度歸零，根本性解決了傳統導航演算法抵達目標時殘留速度過大而衝出目標點的缺陷。
4. **硬體巨量並行契合度 (GPU Parallelism Compatibility)**：式 (3.26) 之各項約束均具備空間獨立性，非常適配 GPU 單指令多線程（SIMT）架構下的大規模並行狀態前向擴展與評估。

**缺點 (Cons)**：

1. **狀態維度災難 (Curse of Dimensionality)**：將狀態維度擴充至 5D 後，解空間搜索體積呈指數級激增，傳統基於 CPU 的序列啟發式搜尋算法極易因算力耗盡而超時。
2. **動態非凸性 (Kinodynamic Non-convexity)**：非完整約束與雙曲向心力約束使可行狀態空間呈現強烈非凸性，容易使常規局部數值最佳化演算法陷入局部極小值。

### 3.6.2 模型限制 (Limitations)

1. **離散基元庫解析度限制**：本研究後續採用離散運動基元（Motion Primitives）對式 (3.26) 進行數值求解，規劃路徑之多樣性取決於離線基元庫的採樣豐富度。
2. **輪胎非線性滑移省略**：模型基於理想純滾動假設，未納入微觀輪胎摩擦力橢圓與滑移率（Slip Ratio）方程。在結冰或濕滑低摩擦路面上，實際跟隨可能存在微小模型失配。
3. **基元庫依賴訓練環境分佈**：本研究之運動基元依訓練地圖上規劃器實際使用的速度分佈生成。若部署場域與訓練環境差異很大，需重新生成基元庫。
4. **近似求解**：式 (3.26) 為理想的最佳化問題；第四章以「基元搜尋 + 取樣式最佳化（MPPI）+ 輸出驗證」近似求解，不保證全域最佳。硬約束（jerk、禁止倒車、側滑、無碰撞、終端靜止）則由模型結構、安全濾波與輸出驗證保證成立；其中側滑與禁止倒車目前以實驗驗證，尚無形式化證明。
5. **未建模載荷**：搬運物視為與車體剛性固定，不考慮載荷在車上滑動或傾倒；晶圓本身的振動亦未直接建模，以 jerk 上限間接限制。

### 3.6.3 研究基本假設 (Fundamental Assumptions)

為確保數學模型具備良好之解析性與數值求解可行性，本研究依循以下四項工程合理假設：

1. **水平二維工作面 (Planar Surface Assumption)**：假設機器人運行於平坦地面，車體俯仰（Pitch）與側傾（Roll）自由度忽略不計，重力向量方向固定垂直向下。
2. **無側向滑移純滾動 (Ideal Rolling without Lateral Slip)**：在滿足式 (3.13) 之前提下，路面附著力足以使車輪滿足 Pfaffian 非完整約束式 (3.4)。
3. **車體剛體假設 (Rigid Body Dynamics)**：車架與負載視為剛體，忽略避震彈簧微幅變形之動態影響。
4. **靜態已知環境幾何 (Known Static Map)**：在每一次規劃週期內，障礙物位置視為靜態已知。

### 3.6.4 本章小結 (Chapter Summary)

本章為晶圓廠搬運之差速 AMR 構建了二階 5D 狀態轉換模型，推導了防止側滑的向心加速度極限，加入 jerk 上限與禁止倒車兩項運動品質約束，並將幾何無碰撞空間與終端完全靜止條件納入考量，最終在式 (3.25) 與式 (3.26) 中確立了完整的約束最佳控制問題（OCP）。

由於式 (3.26) 具備高維度、非完整微分約束與非凸空間幾何等複雜特性，直接求解難以達到即時。第四章將以兩階段方式近似求解：先以 GPU 平行的運動基元搜尋（db-A* / iDb-A*）找出粗略路線，再以 MPPI 在 jerk 上限內精修，並以安全濾波與輸出前的連續碰撞驗證確保硬約束成立。
