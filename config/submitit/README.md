# Submitit resource presets

DIA and entrapment workflows pass these mappings directly to
`submitit.AutoExecutor.update_parameters`. Select a preset through the workflow's
launcher setting and add workload resource overrides there. Constructor options
such as log folder, interpreter and retry limit remain separate from resources.

Hydra multiruns use `config/hydra/launcher/`, whose plugin has a different schema.
Keep one preset per cluster and partition; use workload overrides for GPU types
and counts. Submission errors propagate for the selected resources.
