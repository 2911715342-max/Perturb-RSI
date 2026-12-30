# Auto-generated BioHarness specification (8a88d4415a)
from perturb_rsi.harness import BioHarnessConfig

evolved_champion_harness = BioHarnessConfig(
    donor_centering='donor_residualized',
    escape_filter='none',
    escape_threshold=0.55,
    graph_hops=2,
    graph_denoising='corr_prune',
    graph_prune_quantile=0.42,
    feature_mode='prior_plus_grn_svd',
    arch_family='graph_epistatic_net',
    epistasis_mode='low_rank_bilinear',
    loss_fn='all_gene_mse',
    use_target_knockdown_prior=True,
    hidden_dim=112,
    epi_dim=24,
    lr=0.018,
    weight_decay=0.0005,
    epochs=140,
    self_train_mode='off',
    self_train_rounds=0,
    ensemble_k=1,
    allow_global_leakage=False,
    mean_shrinkage_alpha=0.0,
)
