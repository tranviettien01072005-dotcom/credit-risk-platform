export interface Meta {
  generated_at: string;
  data_source: string;
  synthetic: boolean;
  fingerprint: string;
  champion: string;
  shap_sample: number;
}

export interface SplitInfo {
  n: number;
  bad_rate: number;
}

export interface BenchmarkResult {
  model: string;
  version?: string;
  cv_auc_mean: number | null;
  optuna_trials?: number;
  val_roc_auc: number | null;
  val_expected_profit: number | null;
  test_roc_auc: number | null;
  test_pr_auc: number | null;
  test_gini: number | null;
  test_ks: number | null;
  test_brier: number | null;
  test_logloss: number | null;
  test_ece: number | null;
  cal_intercept: number | null;
  cal_slope: number | null;
  threshold: number | null;
  test_approval_rate: number | null;
  test_bad_rate_approved: number | null;
  test_expected_profit: number | null;
  fit_seconds: number | null;
  role: string;
}

export interface Benchmark {
  champion: string;
  split: Record<string, SplitInfo> & { seed?: number; cv_folds?: number };
  results: BenchmarkResult[];
  config?: {
    name?: string;
    models?: string[];
    tune?: boolean;
    tune_trials?: number;
    imbalance?: string;
    calibration?: string;
    cv_folds?: number;
    scorecard?: { base_score?: number; base_odds?: number; pdo?: number };
  };
}

export interface DataQualityCheck {
  id: string;
  table: string;
  check: string;
  status: string;
  detail: string;
}

export interface DataQuality {
  summary: { pass: number; warn: number; fail: number };
  target: { rows: number; bad: number; bad_rate: number; good: number };
  checks: DataQualityCheck[];
  missing: Record<string, Record<string, number>>;
  rows: Record<string, number>;
}

export interface HistBin {
  bin_left: number;
  bin_right: number;
  good: number;
  bad: number;
}

export interface CatRate {
  cat: string;
  n: number;
  bad: number;
  bad_rate: number;
}

export interface Eda {
  numeric_key_features: string[];
  histograms: Record<string, HistBin[]>;
  categorical_default_rates: Record<string, CatRate[]>;
  missing_top: Array<{ feature: string; missing_rate: number }>;
  score_histogram_test: HistBin[];
  target_by_split: Record<string, SplitInfo>;
  correlation_target_note?: string;
}

export interface FeatureRow {
  feature: string;
  kind: string;
  test: string;
  statistic: number | null;
  p_value: number | null;
  effect_size: number | null;
  ks_stat: number | null;
  ks_p_value: number | null;
  corr_with_target: number | null;
  n: number | null;
  missing_rate: number | null;
  q_value_bh: number | null;
  significant_5pct: boolean;
  mutual_information: number | null;
  l1_abs_coef: number | null;
  vif: number | null;
}

export interface AblationRow {
  step: number;
  group_added: string;
  n_features: number;
  model: string;
  val_roc_auc: number | null;
  val_ks: number | null;
  val_brier: number | null;
  val_gini: number | null;
  fit_seconds: number | null;
}

export interface FeatureSelection {
  top25: FeatureRow[];
  n_features: number;
  n_significant: number;
  n_corr_dropped: number;
  ablation: AblationRow[];
}

export interface ScorecardBin {
  feature: string;
  bin: string;
  interval?: string;
  count: number;
  bad: number;
  good: number;
  bad_rate: number;
  woe: number;
  iv: number;
  coefficient: number;
  points: number;
}

export interface Scorecard {
  source_model: string;
  base_points: number;
  factor: number;
  offset: number;
  scorecard: { base_score: number; base_odds: number; pdo: number };
  iv: Array<{ feature: string; iv: number }>;
  bins: ScorecardBin[];
}

export interface CalibrationSummaryRow {
  model: string;
  role: string;
  brier: number | null;
  ece: number | null;
  cal_intercept: number | null;
  cal_slope: number | null;
  logloss: number | null;
  roc_auc: number | null;
}

export interface CalibrationPoint {
  bin: number;
  count: number;
  mean_predicted: number;
  observed: number;
  gap: number;
  model?: string;
}

export interface CalibrationMethodRow {
  method: string;
  fit_on: string;
  eval_on: string;
  brier: number | null;
  ece: number | null;
  logloss: number | null;
  cal_intercept: number | null;
  cal_slope: number | null;
}

export interface Calibration {
  available: boolean;
  reason?: string;
  summary?: CalibrationSummaryRow[];
  curves?: Record<string, CalibrationPoint[]>;
  methods?: CalibrationMethodRow[];
}

export interface ShapGlobal {
  feature: string;
  mean_abs_shap: number;
}

export interface PermutationImportance {
  feature: string;
  importance_mean: number;
  importance_std: number;
}

export interface LocalContribution {
  feature: string;
  shap_value?: number;
  contribution_logodds?: number;
  points?: number;
  points_lost_vs_best_bin?: number;
  direction?: string;
  method?: string;
  bin?: string;
}

export interface ScorecardReason {
  feature: string;
  bin: string;
  points: number;
  points_lost_vs_best_bin: number;
}

export interface LocalExplanation {
  row: number;
  pd: number;
  score: number;
  grade: string;
  decision: string;
  base_value: number;
  raw_output: number;
  top_contributions: LocalContribution[];
  adverse_reason_codes_shap: string[];
  adverse_reason_codes_scorecard?: ScorecardReason[];
}

export interface Pdp {
  feature: string;
  curve: Array<{ feature_value: number; avg_pd: number }>;
}

export interface Xai {
  scale: string;
  global: ShapGlobal[];
  permutation: PermutationImportance[];
  local: Record<'highest_risk' | 'median_risk' | 'lowest_risk', LocalExplanation>;
  pdp: Pdp | null;
  base_value: number;
  sample_size: number;
}

export interface FairnessGroupRow {
  group: string;
  n: number;
  share: number;
  approval_rate: number;
  bad_rate_approved: number | null;
  observed_default_rate: number;
  mean_pd: number;
  roc_auc: number | null;
}

export interface FairnessAttr {
  table: FairnessGroupRow[];
  disparate_impact: {
    reference_group: string;
    min_approval_rate_ratio: number;
    flagged_groups: string[];
    table: Array<{ group: string; approval_rate: number; ratio_vs_reference: number }>;
  };
}

export interface StageSummaryRow {
  stage: number;
  n: number;
  exposure: number;
  avg_pd: number;
  ecl: number;
}

export interface StressRow {
  scenario: string;
  mean_pd: number;
  total_ead: number;
  ecl_12m: number;
  ecl_recognised: number;
  el_pd_lgd_ead: number;
}

export interface RiskPortfolio {
  n: number;
  total_ead: number;
  mean_pd: number;
  observed_default_rate_test: number;
  expected_loss_pd_lgd_ead: number;
  ecl_12m_base_stage1: number;
  ecl_coverage_ratio: number;
  ecl_stage2_top20pct: number;
  ecl_stage3_top2pct_defaulted: number;
  mean_score: number;
  median_score: number;
  grade_counts: Record<string, number>;
  grade_exposure: Record<string, number>;
  grade_pd_mean: Record<string, number>;
  grade_ecl: Record<string, number>;
}

export interface RiskPolicy {
  count_approve?: number;
  count_refer?: number;
  count_decline?: number;
  approval_rate: number;
  refer_rate: number;
  decline_rate: number;
  rules: Record<string, number>;
  note?: string;
  dti_proxy?: string;
  lti_proxy?: string;
}

export interface Risk {
  model: string;
  data_source: string;
  synthetic: boolean;
  assumption_based: boolean;
  disclaimer: string;
  assumptions: Record<string, unknown>;
  portfolio: RiskPortfolio;
  stage_summary_base: StageSummaryRow[];
  stress: StressRow[];
  rwa: {
    standardised_approach_rwa: number;
    standardised_risk_weights_by_grade: Record<string, number>;
    irb_retail_other_rwa: number;
    irb_capital_requirement: number;
    irb_mean_risk_weight: number;
    note?: string;
  };
  policy: RiskPolicy;
  worked_example: {
    applicant_position: number;
    pd: number;
    score: number;
    grade: string;
    ead_assumed: number;
    lgd: number;
    ccf: number;
    eir: number;
    ecl_12m: number;
    ecl_lifetime: number;
    formula: string;
    note: string;
  };
}

export interface MonthlyVintage {
  period: number | string;
  n: number;
  observed_bad_rate: number;
  mean_predicted_pd: number;
  roc_auc: number | null;
  gini: number | null;
  approval_rate: number | null;
  calibration_gap: number;
}

export interface MonitoringVintage {
  available: boolean;
  column?: string;
  split_month?: number;
  early_roc_auc?: number;
  late_roc_auc?: number;
  early_mean_pd?: number;
  late_mean_pd?: number;
  late_bad_rate?: number;
  monthly?: MonthlyVintage[];
  oot?: Omit<MonitoringVintage, "oot" | "monthly">;
  reason?: string;
}

export interface Monitoring {
  model: string;
  data_source: string;
  synthetic: boolean;
  reference: string;
  actual: string;
  score_psi: number;
  score_psi_band: string;
  psi_bands: Array<{ feature: string; kind: string; csi: number; band: string }>;
  n_features_csi_gt_0_1: number;
  n_features_csi_gt_0_25: number;
  performance: Record<string, number>;
  vintage: MonitoringVintage;
}

export interface RegistryEntry {
  name: string;
  version: string;
  path?: string;
  created_at: string;
  data_fingerprint?: string;
  fingerprint?: string;
  synthetic: boolean;
  seed?: number;
  metrics?: Record<string, number | null>;
  roc_auc?: number | null;
  gini?: number | null;
  ks?: number | null;
  brier?: number | null;
  hyperparams?: Record<string, unknown>;
  data_source: string;
  role: string;
  notes?: string;
}

export interface AuditEntry {
  timestamp: string;
  actor: string;
  action: string;
  details: unknown;
}

export interface Governance {
  registry: RegistryEntry[];
  model_card: string;
  audit_log_tail: AuditEntry[];
}

export interface DashboardData {
  meta: Meta;
  benchmark: Benchmark;
  data_quality: DataQuality;
  eda: Eda;
  feature_selection: FeatureSelection;
  scorecard: Scorecard;
  calibration: Calibration;
  xai: Xai;
  fairness: Record<string, FairnessAttr>;
  risk: Risk;
  monitoring: Monitoring | null;
  governance: Governance;
}

export interface ScoreResponse {
  history_available: boolean;
  synthetic: boolean;
  data_source: string;
  model: string;
  pd: number;
  score: number;
  grade: string;
  decision: string;
  threshold: number;
  reasons: Array<Record<string, unknown>>;
}

export interface EclRequest {
  pd: number;
  drawn: number;
  undrawn: number;
  contract_type: string;
  pd_origination?: number;
  days_past_due: number;
  default_flag: boolean;
}

export interface EclResponse {
  stage: number;
  pd: number;
  lgd: number;
  ead: number;
  ccf: number;
  eir: number;
  ecl_12m: number;
  ecl_lifetime: number;
  ecl_recognised: number;
  assumption_based: boolean;
  note: string;
}
