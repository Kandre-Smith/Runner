```mermaid
flowchart TB
    subgraph DATA["📦 数据层"]
        A1["load_iris()<br/>sklearn Fisher Iris<br/>150样本 × 4特征"]
        A2["load_from_csv()<br/>外部鸢尾花CSV<br/>（迁移聚类）"]
        A1 --> A3["Pandas DataFrame<br/>+ target + target_name"]
        A2 --> A3
    end

    subgraph EDA["🔍 EDA 探索性分析"]
        B1["get_statistics()<br/>均值/方差/分位数"]
        B2["plot_feature_distributions()<br/>4类特征直方图"]
        B3["plot_correlation_heatmap()<br/>特征相关性矩阵"]
    end

    subgraph PREPROCESS["⚙️ 数据预处理"]
        C1["StandardScaler<br/>标准化 (μ=0, σ=1)"]
        C2["MinMaxScaler<br/>归一化 [0,1]"]
        C1 --> C3["→ 选定 StandardScaler<br/>（Silhouette 对比验证）"]
        C2 --> C3
    end

    subgraph ELBOW["📏 肘部法则"]
        D1["BaselineKMeans<br/>K=1 ~ 10"]
        D1 --> D2["plot_elbow_method()<br/>惯性值 WCSS 曲线"]
        D2 --> D3["→ K=3 最优<br/>WCSS下降拐点清晰"]
    end

    A3 --> B1 & B2 & B3
    B1 & B2 & B3 --> C1 & C2
    C3 --> D1

    subgraph BASELINE["📊 Baseline K-means++"]
        E1["BaselineKMeans<br/>init='k-means++'<br/>n_init=10"]
        E1 --> E2["输出: labels_ / centers_ / inertia_"]
    end

    D3 --> E1

    subgraph PSO["⭐ PSO-Kmeans 核心创新"]
        F1["粒子群初始化<br/>30粒子 × 12维<br/>（K×d=3×4）"]
        F1 --> F2["适应度评估<br/>fitness = 1/(1+WCSS)"]
        F2 --> F3["PSO 全局搜索<br/>速度更新 + 位置更新<br/>w=0.72, c1=c2=1.49<br/>早停: 15代无改进"]
        F3 --> F4["提取 gbest<br/>→ 初始聚类中心"]
        F4 --> F5["Lloyd 迭代精调<br/>分配→更新→收敛<br/>≤300轮"]
        F5 --> F6["输出: labels_ / centers_<br/>inertia_ / convergence_curve_"]
    end

    subgraph FCM["⭐ FCM 模糊C均值 辅助创新"]
        G1["随机初始化隶属度矩阵 U<br/>每行归一化 (Σu=1)"]
        G1 --> G2["加权更新聚类中心<br/>c_j = Σ(u^m_ij · x_i) / Σ(u^m_ij)"]
        G2 --> G3["更新隶属度矩阵<br/>u_ij ∝ 1/d²^(1/(m-1))<br/>模糊因子 m=2.0"]
        G3 --> G4{"||U_new - U_old|| < 10⁻⁵ ?"}
        G4 -- 否 --> G2
        G4 -- 是 --> G5["收敛: U_ / centers_"]
        G5 --> G6["硬化: labels_ = argmax(U_)"]
        G6 --> G7["边界样本识别<br/>max_membership < 0.6"]
    end

    D3 --> F1
    D3 --> G1

    subgraph EVAL["📐 7项评估指标"]
        H1["内部指标<br/>Silhouette / CH / DB"]
        H2["外部指标<br/>ARI / NMI / FMI"]
        H3["模糊专用<br/>PC (划分系数)<br/>PE (划分熵)"]
    end

    subgraph COMPARE["🏆 六算法统一对比"]
        I1["1. K-means (random init)"]
        I2["2. K-means++"]
        I3["3. PSO-Kmeans ⭐"]
        I4["4. FCM ⭐"]
        I5["5. Ward 层次聚类"]
        I6["6. DBSCAN<br/>网格搜索 eps ∈ [0.5,4.0]<br/>min_samples ∈ {2,3,5}"]
        I1 & I2 & I3 & I4 & I5 & I6 --> I7["evaluate_all() × 6<br/>→ comparison_all_algorithms.csv"]
        I7 --> I8["plot_algorithm_radar_comparison()<br/>六算法雷达图"]
    end

    E2 --> EVAL
    F6 --> EVAL
    G6 --> EVAL
    EVAL --> COMPARE

    subgraph VIS["🎨 13种可视化输出"]
        J1["PCA散点图<br/>聚类标签 vs 真实标签"]
        J2["Seaborn Pairplot<br/>特征两两散点矩阵"]
        J3["雷达图<br/>簇心四维特征差异"]
        J4["PSO收敛曲线<br/>适应度 vs 迭代次数"]
        J5["FCM隶属度热力图<br/>行=样本, 列=簇"]
        J6["FCM边界分析图<br/>最大隶属度分布"]
        J7["惯性值分布直方图<br/>单峰/多峰诊断"]
        J8["六算法雷达图"]
    end

    COMPARE --> VIS

    subgraph DEFENSE["🛡️ 五层防御体系验证"]
        K1["L1: K-means++ 中心间距"]
        K2["L2: 惯性值 CV (50 runs)"]
        K3["L3: ARI鲁棒性 (30 seeds)"]
        K4["L4: 惯性值直方图 (100 runs)"]
        K5["L5: Ward种子预引导"]
        K1 --> K2 --> K3 --> K4 --> K5
        K5 --> K6["→ 每层判定 PASS/FAIL<br/>CV=0.127 → 证明局部最优风险"]
    end

    VIS --> DEFENSE

    subgraph TRANSFER["🔄 迁移聚类分析"]
        L1["load_from_csv()<br/>加载外部鸢尾花CSV"]
        L1 --> L2["同一 StandardScaler"]
        L2 --> L3["同一 PSO-Kmeans + FCM 流水线"]
        L3 --> L4["源 vs 目标 ARI 对比"]
        L4 --> L5["→ 验证算法泛化能力<br/>ARI降幅 < 0.02 (15%噪声)"]
    end

    DEFENSE --> TRANSFER
    TRANSFER --> M["✅ 结论: PSO-Kmeans全局搜索<br/>+ FCM软聚类边界量化<br/>+ 六算法评估矩阵<br/>+ 迁移验证泛化能力"]

    style PSO fill:#e8f5e9,stroke:#2e7d32,stroke-width:3px
    style FCM fill:#fff3e0,stroke:#ef6c00,stroke-width:3px
    style COMPARE fill:#e3f2fd,stroke:#1565c0,stroke-width:2px
    style DEFENSE fill:#fce4ec,stroke:#c62828,stroke-width:2px
    style TRANSFER fill:#f3e5f5,stroke:#6a1b9a,stroke-width:2px
```

## PlantUML 版本 (备用)

```plantuml
@startuml
title 基于 PSO-Kmeans + FCM 的鸢尾花聚类分析\n完整实现流程

|数据层|
start
:load_iris() 加载 Fisher Iris\n或 load_from_csv() 加载外部 CSV;
:构建 Pandas DataFrame\n(target + target_name);

|EDA|
:统计描述 get_statistics();
:特征分布直方图;
:相关性热力图;

|预处理|
:StandardScaler 标准化\n(μ=0, σ=1);
note right: 对比 MinMaxScaler\n选用 StandardScaler

|肘部法则|
:K-means K=1~10;
:绘制惯性值 WCSS 曲线;
:确定最优 K=3;

fork
  |⭐ PSO-Kmeans|
  :粒子群初始化\n30粒子 × 12维;
  :适应度 1/(1+WCSS);
  :PSO全局搜索\nw=0.72, c1=c2=1.49;
  :提取gbest → 初始中心;
  :Lloyd迭代精调 ≤300轮;
  :输出 labels_/centers_/inertia_;

fork again
  |⭐ FCM|
  :随机初始化隶属度矩阵U;
  :加权更新聚类中心;
  :更新隶属度矩阵 (m=2.0);
  repeat
    :迭代;
  repeat while (||U_new - U_old|| ≥ 10⁻⁵?)
  :收敛: U_/centers_;
  :硬化 labels_ = argmax(U_);
  :边界识别 max_mem < 0.6;

fork again
  |Baseline K-means++|
  :K-means++ n_init=10;
  
endfork

|六算法统一评估|
:K-means(random)/K-means++/PSO-Kmeans\n/FCM/Ward/DBSCAN;
:7项指标评估;
note right
  内部: Silhouette/CH/DB
  外部: ARI/NMI/FMI
  模糊: PC/PE
endnote
:六算法雷达图;

|可视化 (13种)|
:PCA散点图/Pairplot/雷达图;
:PSO收敛曲线;
:FCM隶属度热力图/边界分析;
:惯性值分布直方图;

|五层防御验证|
:L1 中心间距 → L2 CV(50runs)\n→ L3 ARI(30seeds) → L4 直方图(100runs)\n→ L5 Ward种子;
:判定 PASS/FAIL;

|迁移聚类|
:load_from_csv() 加载新数据集;
:同一流水线运行;
:源 vs 目标 ARI 对比;

stop

@enduml
```
