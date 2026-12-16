# Restore exact PPO counterfactuals for the formal candidate

The same-epoch comparison reports lower SSIM and Fiji Rave and higher FID for the sensitivity-control run than for the prior exact-counterfactual run. The comparison is not a clean causal test: the runs used different `retain_flow_activations` settings (2 versus 3). The selected 20-image preview also shows mostly pale, diffuse DAB signal, but it contains predictions only, not the paired reference images.

The sensitivity candidate differs from `mist_her2_spatial_dab_state_detail.json` only in three PPO settings: it samples one Euler step uniformly, uses the `frozen_flow_cv` endpoint approximation, and applies exact correction with probability 0.25. These choices increase estimator variance; the local-Jacobian approximation is not supported by image-quality evidence yet.

`mist_her2_spatial_dab_state_detail_exact_cf.json` restores the full exact leave-one-step-out PPO estimator: all Euler steps contribute and each counterfactual suffix is recomputed. The flow objective, generator losses, critic objective, reward, architecture, and optimizer settings are otherwise kept identical to the state-detail candidate. This is a rollback of the unverified PPO speed approximation, not a claim that exact PPO has solved the visible staining defects.

Use this config for any new run intended to retain the prior exact PPO method. It cannot change an already-running process or safely convert a sensitivity checkpoint into an exact-method checkpoint. For a causal estimator comparison, both arms must also use identical `retain_flow_activations`, seed, data order, checkpoint initialization, and evaluation protocol.
