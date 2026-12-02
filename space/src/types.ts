export interface FilmCue {
  scene: number;
  chapter_id: string;
  visual: string;
  text: string;
  start: number;
  end: number;
}

export interface TopMove {
  uci: string;
  san: string;
  prob: number;
  is_solution: boolean;
}

export interface AlphaEval {
  top5: TopMove[];
  top_uci: string;
  top_san: string;
  solution_prob: number;
  entropy: number;
  fm_solved: boolean;
  pv_solved: boolean;
}

export interface LayerThoughtStep {
  layer: string;
  label: string;
  top_uci: string;
  top_san: string;
  top_prob_pct: number;
  sol_prob_pct: number;
  blunder_prob_pct?: number;
  post_ln_solved?: boolean;
  sol_rank: number;
  tuned_solved: boolean;
}

export interface WdlTriple {
  win_pct: number;
  draw_pct: number;
  loss_pct: number;
}

export interface ShowcasePuzzle {
  puzzle_id: string;
  rating: number;
  themes: string[];
  game_url: string;
  fen: string;
  turn: "w" | "b";
  setup_move_uci: string;
  solution_uci: string[];
  solution_san: string[];
  pv_fens: string[];
  solved_layers: number[];
  value_head?: {
    current: WdlTriple;
    after_solution: WdlTriple;
    after_blunder: WdlTriple;
  };
  layer_trace: LayerThoughtStep[];
  by_alpha: Record<string, AlphaEval>;
}

export interface ConceptPrefCurve {
  label: string;
  color: string;
  means_cp: number[];
  ci95_cp: number[];
}

export interface SteeringLayerPoint {
  layer: string;
  mean_pct: number;
  sd_pct: number;
  modal_alpha: number;
  grad_cosine?: number | null;
  ref_mean_pct?: number;
  delta_vs_ref_pp?: number;
}

export interface SteeringConceptCurve {
  label: string;
  color: string;
  mean_abs_delta_pp: number | null;
  layers: SteeringLayerPoint[];
}

export interface RandomLayerPoint {
  layer: string;
  mean_pct: number;
  ci95_lo_pct: number;
  ci95_hi_pct: number;
  ref_mean_pct?: number;
  delta_vs_ref_pp?: number;
}

export interface ModalShard {
  shard_id: string;
  gpu_name: string;
  directions_computed: number;
  conditions_computed: number;
  elapsed_sec: number;
  est_usd: number;
}

export interface BillingLineItem {
  object_id: string;
  description: string;
  resource: string;
  cost: string;
}

export interface ReproBundle {
  meta: {
    paper_title: string;
    authors: string;
    venue: string;
    verdict: string;
    verdict_detail: string;
    github_url: string;
    release_tag: string;
    precision: string;
    hardware: string;
    layers: string[];
    layer_labels: string[];
    strengths_13: number[];
  };
  headline: {
    sweep_shape: [number, number];
    precision: string;
    baseline_pct: number;
    baseline_solved: number;
    layer13_threats_opp_mccv_mean_pct: number;
    layer13_threats_opp_mccv_sd_pct: number;
    layer13_fixed_alpha_minus05_pct: number;
    layer13_fixed_gained: number;
    layer13_fixed_regressed: number;
    layer13_general_forgotten_pct: number;
    layer13_general_never_solved_pct: number;
    multi_seed_robustness: Array<{
      seed: number;
      heldout_mean_pct: number;
      heldout_sd_pct: number;
      most_selected_strength: number;
    }>;
    forgotten_transfer: {
      n_heldout_clean: number;
      n_unsteered_solved: number;
      n_recovered_n100: number;
      recovery_pct_n100: number;
      n_recovered_n10000: number;
      recovery_pct_n10000: number;
      paper_target_pct: number;
    };
    random_controls_50: {
      n_random_vectors: number;
      n_layers: number;
      layer13_mean_pct: number;
      layer13_sd_pct: number;
      layer13_ci95_lo_pct: number;
      layer13_ci95_hi_pct: number;
      layer13_t_crit: number;
      layer13_max_random_pct: number;
      layer13_gap_vs_random_pp: number;
      layer13_z_score: number;
      layer13_rank: string;
      layer13_nonparametric_p: number;
      all_layers_random_mean_min_pct: number;
      all_layers_random_mean_max_pct: number;
    };
    joint_headline_mccv: {
      joint_heldout_mean_pct: number;
      joint_heldout_sd_pct: number;
      l13_threats_opp_win_splits: number;
      total_splits: number;
    };
    modal_metered_usd: string;
    modal_billed_usd: string;
  };
  figure6: {
    baseline_pct: number;
    preferences: Record<string, ConceptPrefCurve>;
    steering: Record<string, SteeringConceptCurve>;
    random50: {
      mean_abs_delta_pp: number | null;
      max_abs_delta_pp: number | null;
      layers: RandomLayerPoint[];
    };
  };
  layer13: {
    alpha_curve: Array<{ alpha: number; solve_rate_pct: number }>;
    mccv_histogram: Array<{ lo: number; hi: number; mid: number; count: number }>;
    multi_seed: Array<{
      seed: number;
      heldout_mean_pct: number;
      heldout_sd_pct: number;
      most_selected_strength: number;
    }>;
    transfer: ReproBundle["headline"]["forgotten_transfer"];
    norms: {
      n100_paper_protocol: number;
      n10000_full_ccrl: number;
      rel_err_n100_vs_author: number;
      rel_err_n10000_vs_author: number;
    };
  };
  showcase_puzzles: ShowcasePuzzle[];
  audits: {
    stockfish8: {
      n_positions_audited: number;
      total_legal_moves_checked: number;
      total_concept_move_pairs_checked: number;
      max_abs_diff_all_concepts_cp: number;
      max_abs_diff_safety_concepts_cp: number;
      passed_1e4_tolerance: boolean;
      elapsed_seconds: number;
    };
    leakage: {
      n_general: number;
      n_forgotten_raw: number;
      n_puzzle_id_overlap: number;
      n_heldout_clean: number;
      n_missing_pgn_histories: number;
      bonus_fen_overlap_after_id_exclusion: number;
    };
    ccrl_alignment: {
      concept_deltas_fen_vs_raw_mismatches: number;
      cross_os_oswalk_bug_detected: boolean;
      independent_boards_sampled: number;
    };
    board_cache_parity: {
      unsteered_pv_fm_exact_match: boolean;
      steered_pv_fm_exact_match: boolean;
      max_entropy_abs_diff: number;
    };
    modal_calibration: {
      gpu_name: string;
      strict_fp32_allow_tf32: boolean;
      baseline_10k_solved: number;
      parity_200p_eager_steer_exact: boolean;
      deterministic_backward_32b_16L_finite: boolean;
    };
    modal_gradients_summary: {
      min: number;
      mean: number;
      median: number;
      max: number;
      l13_threats_opponent_ph: number;
    };
    modal_billing_summary: {
      metered_cost: string;
      billed_cost: string;
    };
    modal_billing_receipt: BillingLineItem[];
    modal_shards: ModalShard[];
    modal_total_gpu_hours: number;
    tests_passed: number;
    tests_total: number;
    cpu_vs_gpu_l13_exact_match_pct: number;
  };
}
