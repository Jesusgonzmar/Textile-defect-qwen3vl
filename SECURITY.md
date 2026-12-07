# Politica de seguridad / Security policy

**Idiomas / Languages:** [Español](#espanol) · [English (UK)](#english-uk)

## Espanol

Si encuentras una vulnerabilidad, informala de forma privada mediante el formulario
["Report a vulnerability"](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/security/advisories/new)
de GitHub, en lugar de abrir una issue publica.

Nota: el proyecto carga los checkpoints con `torch.load(..., weights_only=True)`, que evita
ejecutar codigo arbitrario al deserializar. Aun asi, carga solo checkpoints en los que confies.

## English (UK)

If you find a vulnerability, please report it privately using GitHub's
["Report a vulnerability"](https://github.com/Jesusgonzmar/textile-defect-qwen3vl/security/advisories/new)
form rather than opening a public issue.

Note: the project loads checkpoints with `torch.load(..., weights_only=True)`, which avoids
executing arbitrary code when deserialising. Even so, only load checkpoints that you trust.
