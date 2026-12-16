# Diagnóstico do SimOpt frente à tese (ARTEA + IGDM-D)

> **Documento histórico.** Diagnóstico do código original (hoje em `legacy/`), feito antes da
> refatoração; os caminhos de arquivo citados abaixo são desse código. Ele motivou a arquitetura em
> [ARCHITECTURE.pt.md](../ARCHITECTURE.pt.md), e as decisões que resolvem cada item estão lá e em
> [PARAMETERS.md](../PARAMETERS.md). Mantido para rastrear por que cada mudança foi feita.

Referência teórica: TD008/2026, Cap. 4 (ARTEA como oráculo), Cap. 6 (IGDM-D) e Seção 7.1 (IGD e IBFGS).
Estado do código: `main` @ `6a0a02e`. Nada foi alterado no repositório.

Legenda de gravidade: **[A]** contradiz a teoria ou é bug · **[M]** desvio que precisa de decisão/documentação · **[B]** qualidade/eficiência.

---

## 1. IBFGS — o amortecimento de Powell

Arquivo: `src/InexactBFGSOptimizer.cpp:170-183`, constantes em `include/InexactBFGSOptimizer.hpp:30-33`.

### 1.1 [A] O amortecimento está aplicado ao vetor errado

O código faz, com `H` = aproximação da **inversa** da Hessiana:

```
fac   = 0.2 + 0.65 * (1 - clamp(sᵀy / yᵀHy, 0, 1))²
se sᵀy < fac · yᵀHy:
    θ = (1 - fac) yᵀHy / (yᵀHy - sᵀy)
    y ← θ y + (1 - θ) H y
```

Problemas:

1. **Mistura de grandezas incompatíveis.** `y` é diferença de gradientes; `H y` é um *passo* (H leva gradientes em passos). O Powell clássico (Nocedal & Wright, 2006, Proc. 18.2) é formulado para a matriz direta `B` e faz `r = θ y + (1-θ) B s` — aí `B s` tem a mesma natureza de `y`. Trocar `B s` por `H y` não é a forma dual correta.
2. **A garantia de curvatura não vale.** O θ acima é exatamente o que torna `θ sᵀy + (1-θ) yᵀHy = fac·yᵀHy > 0`. Mas, depois da troca, a curvatura real é `sᵀỹ = θ sᵀy + (1-θ) sᵀHy`, e `sᵀHy ≠ yᵀHy` em geral (pode inclusive ser negativo). Ou seja: o θ foi calculado para uma quantidade e aplicado a outra. É por isso que o código ainda precisa do teste `sy > curvatureThreshold` e do "skip" logo abaixo.
3. **A forma dual coerente** (para H) amortece **s**, não y: `s̃ = θ s + (1-θ) H y`, que dá `s̃ᵀy = θ sᵀy + (1-θ) yᵀHy = fac·yᵀHy` — exatamente a fórmula de θ que já está no código. O θ está certo; o vetor amortecido está errado.
4. **`fac` adaptativo em [0,2; 0,85] não existe na literatura.** Powell usa 0,2 fixo (com 0,8 no numerador). Um fator até 0,85 força mistura forte mesmo com curvatura razoável.

### 1.2 [A] A tese não tem amortecimento nenhum

A Seção 7.1 descreve o BFGS **padrão**, com `ρk = 1/ykᵀpk` e `yk` = diferença dos gradientes inexatos, `H0 = I`. Qualquer amortecimento, mesmo correto, é um desvio do texto e precisa ser (a) removido ou (b) opcional, desligado por padrão e documentado.

**Recomendação:** padrão = BFGS da tese + pular a atualização quando `sᵀy ≤ ε‖s‖‖y‖` (regra clássica de "skip"); damping de Powell correto (forma dual sobre `s`) como opção explícita.

### 1.3 [A] A salvaguarda de H.8 não certifica as constantes da teoria

Código (`:149`, `:201`): testa `-gᵀp ≥ c1‖g‖²` com `c1 = 1e-3` **na direção não normalizada** `p = -Hg`, e só depois normaliza para `‖s‖ = ‖g‖`. Após a normalização, `-gᵀs = (-gᵀp)·‖g‖/‖p‖`, logo a constante efetivamente garantida é `c1·‖g‖/‖p‖`, que varia com k e pode ficar arbitrariamente pequena. A (5.10a) com `c1'` fixo **não** fica garantida.

Correção: normalizar primeiro, depois testar `-gᵀs ≥ c1'‖g‖²` (equivale ao teste de ângulo `cos∠(-g, s) ≥ c1'`, já que `‖s‖ = ‖g‖`).

### 1.4 [M] Possível inconsistência no próprio texto da tese (vale conferir)

A Seção 7.1 diz que `s` é normalizada para (5.10b) com `c2' = 1` e que (5.10a) é garantida com `c1' = 1`. Mas, com `c1' = c2' = 1`:

`‖g‖² ≤ -gᵀs ≤ ‖g‖‖s‖ ≤ ‖g‖²`

A igualdade em Cauchy–Schwarz força **`s = -g`**. Ou seja, com essas constantes o IBFGS degeneraria em IGD em toda iteração. O código usa `c1 = 1e-3`, o que faz sentido na prática, mas então a H.12 exige `ζ < c1'/c2' = 1e-3`, e isso precisa aparecer no texto e no README. (A escolha γ1 = γ2 = 1e-3 / 1e-1 para o IBFGS é coerente com um ζ pequeno.)

### 1.5 [B] Outros pontos do IBFGS
- `goto after_direction` (`:167`) e `std::cerr` a cada iteração com curvatura ruim (`:210`).
- Em falha do primal, `status.algorithmType` é gravado como `Inexact`, não `InexactBFGS` (`:80`, copiado do IGD).
- A atualização da inversa (`:193-194`) está correta (expansão padrão), mas recalcula `H*y` três vezes. Irrelevante para m = 8, mas vale simetrizar `H` periodicamente.
- `c1` está documentado como "Armijo constant", mas é a constante c1' da H.8.

---

## 2. Oráculo (ARTEA) — `SimulationBasedOptimizer::solveInexactPrimalAndAdjoint`

Arquivo: `include/SimulationBasedOptimizer.hpp:132-213`. Comparação com o Algoritmo 7 e as Observações 4.1–4.3.

| Item da tese | Código | Situação |
|---|---|---|
| τR,k(0) = min(τ̄R, 0,5 γ1 g_{k-1}), com piso | igual (`:155-157`) | ✅ |
| τψ,k(0) reinicializado a cada novo estado | igual (`:180-182`) | ✅ |
| Teste interno `r ≤ γ2 g_{k,i,j}` | `r ≤ max(γ2 g, piso)` (`:198`) | ⚠️ piso no teste |
| τψ(j+1) = max(piso, ρψ γ2 g) | `0,1 · max(γ2 g, piso)` (`:200`) | ⚠️ pode ficar < piso |
| Teste externo `R ≤ γ1 g_{k,i}` | `R ≤ max(γ1 g, piso)` (`:205`) | ⚠️ idem |
| ρψ = 0,1, ρR = 0,5 | constantes fixas (`:60-63`) | ✅ valores; ⚠️ não configuráveis |
| Salvaguarda: nº máximo de tentativas | existe, mas com heurística opaca | ❌ ver 2.2 |
| γ1, γ2 (fixos ou γk → 0) | `primalToleranceDecay(k)`, `adjointToleranceDecay(k)` | ❌ ver 2.1 |

### 2.1 [A] Padrões de γ perigosos e fora da tese
`src/SimulationBasedOptimizer.cpp:28-29` define por padrão `γ1,k = 1e5 / log(log(k+3))` (≈ 1e6 em k = 0) e `γ2,k = 1/log(k+3)`. Os experimentos sobrescrevem com constantes, mas quem usar a biblioteca "pelo padrão" recebe valores sem sentido teórico. Na tese: γ1 = 60, γ2 = 3 (IGD) e γ1 = γ2 = 1e-3 / 1e-1 (IBFGS), com `τR(0) = γ1` e `τψ(0) = γ2`. A Obs. 4.1 permite γk → 0, mas isso deve ser opção explícita, não o padrão escondido no construtor.

### 2.2 [A] Contador do laço adjunto é cumulativo
`adjointCalls` é zerado uma única vez (`:167`) e comparado com `maxAdjointCalls` (`:202`) em **todas** as passagens do laço externo. Depois que a primeira passagem gasta o orçamento, as seguintes fazem só 1 solve adjunto, e o teste `r ≤ γ2 g` deixa de ser imposto. No Algoritmo 7, j reinicia em 0 a cada novo estado (linha 14).

### 2.3 [A] Esgotar a salvaguarda é tratado como sucesso
Quando `maxSolverCalls`/`maxAdjointCalls` estoura, a função retorna `true`, como se (4.1) estivesse certificada. A tese (Obs. 4.3) diz que a salvaguarda é numérica, então o resultado deveria sair marcado como **não certificado** (flag em `OptStatus`/log). Além disso, o limite é `clamp((M+2)²/100, 10, 100) · τR(0)/τR`: usa `(M+2)²` também no problema 1D e escala com a razão de tolerâncias, o que torna o comportamento difícil de reproduzir.

### 2.4 [M] Warm start inconsistente entre os problemas
- Laplace: o primal reaproveita `phi_` (warm start) — bom para o laço externo do ARTEA.
- EDO: `SecondOrderSimulator::solvePrimal` **reinicia** o estado pela interpolação linear a cada chamada (`src/SecondOrderSimulator.cpp:237`), então cada re-solve do laço externo começa do zero.
- GMRES adjunto (Laplace) parte de x0 = 0 sempre; no laço interno, o ψ anterior é um chute muito melhor.

Isso não muda a teoria, mas afeta diretamente o custo que a tese mede.

### 2.5 [M] Regularização na EDO (conferir com a tese)
`evaluateObjective` da EDO soma `λ(z0 − 1)²` com `λ = 10` (`include/SecondOrderSimulator.hpp:310`). O adjunto **iterativo** soma o gradiente correspondente (`:621`), mas o **direto** está com a linha comentada (`:567`). Com `AdjointMethod::DIRECT`, o gradiente fica inconsistente com o objetivo. Não encontrei esse termo na formulação do Cap. 2. Se ele não está na tese, deveria sair do código (ou virar opção desligada).

### 2.6 [B] Sentinela do adjunto direto
O método direto devolve `adjRes = -1`, então o teste interno passa "por acaso". Funciona, mas o oráculo deveria saber explicitamente que o solve é exato.

---

## 3. IGDM-D (laço externo)

- ✅ `z_{k+1} = z_k + t_k s_k`, parada em `‖∇̄F̃‖ < ε`, passo fixo (H.13) e decrescente `a/(k+1)` (6.2.2).
- ✅ Não implementar a busca linear H.14 é coerente com a tese (§6.2.3: não se aplica a DECO com F inexato). Dá para oferecer como opção para problemas com F exato.
- **[A/M] A estrutura do código não reflete o método.** IGD e IBFGS são duas cópias completas do laço (`InexactGradientOptimizer.cpp` e `InexactBFGSOptimizer.cpp`, ~90 % iguais). Na tese, o IGDM-D é **um** método com direção geral sujeita a H.8. O natural é um único laço IGDM-D que recebe uma *regra de direção* (−g, BFGS, …) e impõe H.8 (c1', c2') de forma genérica: normaliza, testa e cai em −g se falhar. Isso elimina a duplicação e torna explícito o vínculo `ζ < c1'/c2'`.
- **[B]** O critério de divergência `‖g‖ > 100‖g0‖` é heurístico. Tudo bem mantê-lo, mas deve ser configurável e documentado.
- **[B]** `stepFunc_` multiplica a direção dentro de cada otimizador. Melhor: `StepRule` separada.

---

## 4. Arquitetura, build e "repositório de respeito"

### 4.1 Arquitetura de código
- **[A] Simuladores com estado mutável oculto** (`phi_`, `lPhi_`, `c_`, `y_`… como membros). `solvePrimal` tem efeito colateral (warm start implícito), não é reentrante, e `computeFiniteDifferenceGradient` "suja" o warm start do otimizador.
- **[M] Interface `Simulator` mistura física com plotagem** (`plotComparison` via gnuplot) e com detalhes de malha (`getGridSize`, usado pelo otimizador para orçar chamadas).
- **[M] Template em `StateType`** instanciado só para `arma::vec`/`arma::mat`. O otimizador nunca usa o estado, só o repassa. Um tipo de estado opaco por problema simplifica tudo.
- **[B] Código morto:** blocos enormes comentados (versões antigas de `optimize`, `solvePrimal`, `tridiagonalSolver`), `std::cout` dentro de laços quentes, `main.cpp` vazio.
- **[B] Comentários trocados** em `include/OptSettings.hpp:318-319` (`tauPsiInit_` aparece como "primal" e `tauRInit_` como "adjoint").
- **[B] Eficiência:** no laço SOR da EDO, `pxj` é recalculado e realocado a cada iteração, embora não mude dentro do solve (dá para tirar do laço). `dRdzT` (denso 8×P) é alocado a cada solve adjunto. Os warm starts da seção 2.4 são o ganho real.

### 4.2 Build e dependências
- **[A] PETSc obrigatório para tudo** (`pkg-config petsc` no Makefile), mas usado só num teste de comparação de GMRES.
- `-march=native` e `-DUNIT_TESTING` no modo release; dependência implícita de `cblas.h`/`M_PI`, portanto só Linux/GCC.
- README diz `make tests`, mas o alvo é `make test FILE=...`.
- Bibliotecas de terceiros (`catch.hpp`, `json.hpp`, `gnuplot-iostream.h`) misturadas aos headers do projeto em `include/`.
- Sem CI e sem alvo de instalação: ninguém consegue usar como biblioteca (`find_package`).

### 4.3 Higiene do repositório
- **`docs/html/` gerado pelo Doxygen está versionado: 1248 dos 1365 arquivos.** Isso causou o erro de caminho longo no clone e a colisão `namespaceCatch_1_1Detail.js`/`detail.js` no Windows. Deve sair do git e ser publicado pelo CI (GitHub Pages).
- 45 arquivos `*:Zone.Identifier` versionados (lixo de cópia Windows→WSL).
- `media/*.mp4` versionados (aceitável se pequenos; melhor em Releases ou `docs/assets`).
- README com emojis corrompidos (encoding), citando uma classe inexistente (`OptimizerBenchmark`) e terminando em "All rights reserved", o que **contradiz o `LICENSE` MIT**.
- Testes que geram vídeo/plot misturados com testes unitários (`test_optimize.cpp`); tags como `[new]`, `[new2]`.

### 4.4 Citação
- Falta `CITATION.cff` (o GitHub mostra o botão "Cite this repository" a partir dele), BibTeX no README e DOI via Zenodo amarrado a uma release (ex.: `v1.0.0`, "versão da tese").
- Citar a tese e, se fizer sentido, Macedo & Bueno (2025).

---

## 5. Estrutura-alvo proposta

```
SimOpt/
├── CMakeLists.txt            # find_package(Armadillo), opções SIMOPT_BUILD_TESTS/EXAMPLES, install/export
├── CITATION.cff  LICENSE  README.md  CHANGELOG.md
├── include/simopt/
│   ├── core/        # Problem (estado, adjunto, ∂F/∂z), OracleResult, tipos comuns
│   ├── oracle/      # Artea.hpp + ArteaSettings (γ1, γ2, ρR, ρψ, pisos, tetos, máx. tentativas)
│   ├── optim/       # Igdmd.hpp (laço único), H8Safeguard (c1', c2')
│   │   ├── directions/   # SteepestDescent, Bfgs (skip padrão; Powell dual opcional)
│   │   └── steps/        # Constant, Diminishing, Backtracking (só para F exato)
│   ├── problems/    # ode/SecondOrder, laplace/Laplace2D  (sem plot, sem estado oculto)
│   ├── linalg/      # thomas, blockThomas, gmres, sor
│   └── io/          # histórico CSV/JSON, status
├── src/                      # espelha include/
├── examples/                 # reproduz Cap. 7: ode_igd_ibfgs, laplace_igd_ibfgs (+ configs JSON)
├── tests/                    # unitários + invariantes teóricos (ver abaixo)
├── scripts/                  # Python de pós-processamento
├── docs/                     # só fontes (Doxyfile/mkdocs); HTML gerado no CI
└── .github/workflows/        # build+testes (Linux/macOS), docs → Pages
```

Contrato central (o que torna o código "a tese"):

```cpp
struct OracleResult { arma::vec grad; double gnorm; bool certified; OracleStats stats; };
class GradientOracle { virtual OracleResult evaluate(const arma::vec& z, const OracleContext&) = 0; };
class Artea : public GradientOracle { /* Algoritmo 7 literal + Obs. 4.3 */ };

class DirectionRule { virtual arma::vec propose(const IterState&) = 0; virtual void update(...) {} };
class Igdmd { Igdmd(GradientOracle&, DirectionRule&, StepRule&, H8Params{c1p, c2p}); Result run(z0); };
```

Testes de invariantes que valem ouro para revisores:
- ARTEA: com gradiente exato conhecido, verificar `‖∇̄F̃ − ∇F‖ ≤ ζ‖∇F‖` (4.1) nas saídas certificadas.
- H8Safeguard: toda direção aceita satisfaz (5.10a)/(5.10b) com as constantes declaradas.
- BFGS: `H_{k+1} y_k = s_k` (secante) e SPD preservada quando `sᵀy > 0`.
- Adjunto × diferenças finitas nos dois problemas (já existe; manter).

---

## 6. Ordem sugerida de trabalho

1. **Higiene** (sem tocar em lógica): tirar `docs/html`, os `Zone.Identifier` e os blocos mortos; corrigir README/licença; `CITATION.cff`.
2. **Correções teóricas** no código atual, cada uma em um commit: contador do adjunto (2.2), flag de certificação (2.3), piso no lugar certo (Obs. 4.3), padrões de γ da tese (2.1), IBFGS da tese + salvaguarda H.8 pós-normalização (1.1–1.3), gradiente da regularização (2.5).
3. **Testes de invariantes** antes de refatorar (rede de segurança).
4. **Refatoração** para a estrutura da seção 5 + CMake + CI.
5. **Exemplos que reproduzem o Cap. 7** e release `v1.0.0` com DOI.

---

## 7. Segunda análise: γ variável, calibração e normalização do IBFGS

### 7.1 O que realmente aconteceu com γ variável (§7.3.3, Fig. 7.10)

Regra usada: `γ1,k = 1e5 / log log(k+3)`, `γ2,k = 1/log(k+3)`, `τR(0) = 1e-3`, `τψ(0) = 1e-2`.

| k | γ1,k | γ2,k | g abaixo do qual 0,5·γ1·g < τR(0) |
|---|---|---|---|
| 0 | 1,06e6 | 0,91 | 1,9e-9 |
| 1e3 | 5,17e4 | 0,145 | 3,9e-8 |
| 1e5 | 4,09e4 | 0,087 | 4,9e-8 |

Consequências:
- Como a parada é `‖g̃‖ < 1e-6`, `min(τR(0), 0,5·γ1·g)` **sempre** dá `τR(0) = 1e-3`. A tolerância de estado ficou **fixa em 1e-3 a execução inteira**, e o teste externo `R ≤ γ1 g` sempre passa. A parte de estado do ARTEA não atuou: aquele experimento foi, na prática, "estado com tolerância fixa 1e-3 + adjunto adaptativo".
- Para valer `γ1,k ≤ 60` (o valor calibrado), seria preciso `log log(k+3) ≥ 1667`. A Obs. 4.1 é satisfeita só no limite; em termos práticos, a H.12 não é garantida perto do fim, quando `D_R·1e-3 ≫ ‖g‖ ≈ 1e-6`. O critério `‖g̃‖ < ε` pode então indicar convergência falsa. **Vale verificar o gradiente exato no ponto final desses experimentos.**
- Isso explica tempos piores que com γ constante (65,67 % contra 90,21 % de economia): tolerância de estado apertada demais no começo (1e-3, contra até 60 com γ1 constante) e sem afrouxamento.

### 7.2 Por que nenhuma regra γₖ em função de k calibra bem

O número de iterações depende de M, de z0, do passo e da direção (milhares no IGD, centenas no IBFGS). Uma regra em k é, portanto, ou lenta demais (loglog: nunca fica válida) ou rápida demais (exponencial, polinomial: bate no piso 1e-9 e vira o método exato). **k é a variável de controle errada.** O ARTEA já usa a variável certa, `‖g̃‖`. O que falta é o valor de γ, que pela teoria é `γ ≈ ζ / (2D)`, com `D_R` e `D_ψ` constantes do problema. Calibrar γ é estimar D.

### 7.3 Proposta: oráculo autocalibrado

1. **ζ vem da direção, não do usuário.** A H.12 exige `ζ < c1'/c2'`. O IGDM-D conhece c1' e c2' (salvaguarda H.8) e passa `ζ = s·c1'/c2'` (s ≈ 0,5) ao oráculo. IGD: ζ ≈ 0,5. IBFGS com c1' = 1e-3: ζ ≈ 5e-4. Isso explica, de forma teórica, por que o IBFGS precisou de γ ~ 1e-3.
2. **Estimar D_R e D_ψ online.** O gradiente reduzido é afim em ψ, então dois solves adjuntos no mesmo estado dão `D̂_ψ ≈ ‖g_{j+1} − g_j‖ / ‖r_{j+1} − r_j‖`; o análogo vale para o estado. O próprio laço do ARTEA já produz esses pares. Também dá para fazer uma sonda em k = 0 (um gradiente apertado e dois frouxos), com custo ≈ 1 gradiente exato. Como m é pequeno (3 ou 8), dá ainda para estimar `D_ψ = ‖A⁻¹ ∂R/∂z‖` com m solves frouxos.
3. **Dividir o orçamento de erro pelo custo.** Minimizar `a_R·log(1/τR) + a_ψ·log(1/τψ)` sujeito a `D_R τR + D_ψ τψ = ζ g` dá `D_R τR : D_ψ τψ = a_R : a_ψ`, onde `a` = custo por década de redução do resíduo (medido nas estatísticas dos solvers). Resultado: `γ1 = (ζ/D_R)·a_R/(a_R+a_ψ)` e `γ2 = (ζ/D_ψ)·a_ψ/(a_R+a_ψ)`. Some a varredura paramétrica da Fig. 7.1, e a "equação mais cara recebe mais folga" sai automaticamente.

### 7.4 Assimetria estado × adjunto (§7.2.3): provável causa na implementação

Na EDO, os dois sistemas usam o mesmo SOR, mas:
- **estado:** `solvePrimal` reinicia a solução pela interpolação linear a cada chamada (`SecondOrderSimulator.cpp:237`), então o custo é ~ `log(R₀/τR)` com R₀ grande;
- **adjunto:** `tridiagonalSolver` continua a partir de `y_`, que persiste entre chamadas (warm start implícito), então parte de um resíduo pequeno e é pouco sensível a τψ.

Isso explicaria "tempo pouco sensível a γ2, muito sensível a γ1" sem relação com a matemática. É testável: ligar o warm start no estado (ou desligá-lo no adjunto) e repetir a Fig. 7.5. No Laplace é o oposto (estado com warm start via `phi_`, GMRES adjunto partindo de zero), o que precisa ser considerado ao generalizar a conclusão.

Implicação de projeto: warm start tem que ser **explícito e simétrico** (Workspace) e valer igualmente no método exato de referência, para a comparação ser justa. No laço interno do ARTEA, re-resolver deve significar **continuar iterando** do ψ anterior; aí a sobrecarga de chamadas da Fig. 7.9 fica quase nula.

### 7.5 Por que normalizar a direção do IBFGS (‖s‖ = ‖g̃‖)

- O passo t é **fixo** e calibrado para o IGD (t ∝ 1/n_P, ligado a L pela Prop. 2.2). O limite de passo da teoria (H.13, Obs. 6.6: `t < 2c1/(L c2²)`) depende de c2'. Sem normalização, `‖Hg‖` pode ser muito maior que `‖g‖`, e o mesmo t diverge. Normalizar fixa `c2' = 1`: o IBFGS herda o regime de passo do IGD e só **gira** a direção. A comparação IGD × IBFGS fica justa e coberta pela H.8.
- Custo: joga fora a informação de **comprimento** do quasi-Newton (o passo unitário natural), que é metade do ganho clássico do BFGS. O ganho de 80–88 % veio só do ângulo.
- Ressalva teórica: com c1' = 1e-3, `c1 ≈ c1'`, e o limite de passo da Obs. 6.6 fica ~1000× menor que o do IGD. O passo do IGD funciona na prática, mas não está coberto pela H.13. Alternativa: **limitar** em vez de normalizar, `‖s‖ ∈ [c3‖g̃‖, c2'‖g̃‖]`, preservando parte da escala.

### 7.6 Por que a salvaguarda disparava o tempo todo (causa mais provável)

O teste `−g̃ᵀ(Hg̃) ≥ 1e-3‖g̃‖²` é feito **antes** de normalizar, ou seja, testa o quociente de Rayleigh `g̃ᵀHg̃/‖g̃‖² ≥ 1e-3`. Em problemas mal escalados (na EDO, z₀ multiplica termos em 1/Δx²), o gradiente aponta justamente nas direções rígidas, onde o BFGS **corretamente** deixa H com autovalores minúsculos. O teste rejeita as boas direções quasi-Newton e cai em −g̃. O amortecimento "ajudava" porque mantinha H perto de I, inflando os autovalores pequenos. Com o teste de ângulo depois da normalização (`cos∠(−g̃, s) ≥ c1'`), essas direções passam.

### 7.7 Estrutura do oráculo

```
GradientOracle (interface)                    evaluate(z, OracleContext{k, g_prev, zeta}) -> OracleResult
├── FixedToleranceOracle                       # "exato" de referência (τ = 1e-9), mesmo solver e mesmo warm start
└── ArteaOracle                                # Algoritmo 7 literal
     ├── ToleranceController (Strategy)        # define γ1, γ2 em cada chamada
     │    ├── FixedGamma                       # Seção 7.1 da tese (60/3; 1e-3; 1e-1)
     │    ├── ScheduledGamma                   # Obs. 4.1 / Fig. 7.10 (para reproduzir)
     │    └── CalibratedGamma                  # ζ da direção + D̂ online + divisão por custo (7.3)
     ├── ToleranceSafeguards (value object)    # piso, teto, máx. tentativas (Obs. 4.3)
     ├── Problem::solveState/solveAdjoint      # com Workspace explícito (warm start/continuação)
     └── OracleObserver                        # eventos: re-solves, resíduos, D̂, certificação
OracleResult { grad, gnorm, certified, stats{stateSolves, adjointSolves, solverIters, R, r, τR, τψ, D̂R, D̂ψ} }
```

O laço do IGDM-D passa a ζ ao oráculo, o oráculo garante a H.12 (ou avisa `certified = false`) e a direção garante a H.8. Cada hipótese da tese tem um único dono no código.
