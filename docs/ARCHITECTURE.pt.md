# SimOpt: arquitetura proposta

> **Situação.** Documento de projeto (em português; tradução para o inglês em
> [ARCHITECTURE.md](ARCHITECTURE.md)), escrito e aprovado antes da implementação.
> As seções 0–14 registram o plano e as razões de cada escolha. Onde o código seguiu outro caminho
> (formato de saída, pacote Python, árvore de diretórios, build), vale a seção
> [Atualizações após a implementação](#atualizações-após-a-implementação), no fim. O uso está no
> [README](../README.md) e os parâmetros, com os estudos que os fixaram, em
> [PARAMETERS.md](PARAMETERS.md).

Objetivo: cada conceito da tese vira **um tipo** com **um dono** no código; as camadas conversam só por **contratos pequenos** (objetos de requisição e resposta) e dependem apenas da camada de baixo.

## 0. Escopo

| Parte | Regra |
|---|---|
| **Métodos numéricos** (solvers de estado e adjunto) | **Exatamente os da tese.** EDO: SOR com ω da eq. (2.48), para estado e adjunto. Laplace: AF1 (Alg. 2) com Thomas (Alg. 3) e α periódico (eq. 2.106) no estado; GMRES pré-condicionado com restart no adjunto. Otimizados ao máximo **sem trocar o método**. |
| **Oráculo** | ARTEA (Alg. 7, Obs. 4.1–4.3) e o baseline de tolerância fixa (GD, τ = 1e-9). |
| **Otimização** | IGDM-D com as direções da Seção 7.1: IGD (−ĝ) e IBFGS (atualização BFGS, ‖s‖ = ‖ĝ‖, troca para −ĝ se a salvaguarda falhar). Passos constante (H.13) e decrescente (6.2.2). |
| **Extensões que não alteram a teoria** | Permitidas: escolhas *dentro* das liberdades que a tese já dá. Exemplos: como escolher γ1, γ2 (eq. 4.2, Obs. 4.1), qual direção geral usar, desde que satisfaça a H.8, e como atualizar o BFGS. A convergência continua garantida pelos mesmos resultados (Teoremas 6.4, 6.9 e seguintes). |
| **Estrutura, entrada, saída, pós-processamento, build, testes** | Livres para serem novos. |

O que muda o **método** (outro solver, outro oráculo, outra classe de passo) fica na seção 13 como trabalho futuro.

**Dois presets em toda configuração:**
- `thesis`: reproduz exatamente o Cap. 7 (γ fixos, BFGS puro com H0 = I, chute inicial como no código original).
- `recommended`: as melhores escolhas dentro da teoria (seção 14). É o padrão para quem usa a biblioteca.

---

## 1. Visão geral

```
                ┌──────────────────────────────────────────────────────────┐
  ENTRADA       │ app/   Config (JSON) → Registry/Factory → Builder        │
                │        ExperimentRunner (varreduras, repetições), CLI     │
                └───────────────┬──────────────────────────────────────────┘
                                │ monta o grafo de objetos
                ┌───────────────▼──────────────────────────────────────────┐
  OTIMIZAÇÃO    │ optim/ Igdmd ─ DirectionRule (+H8Safeguard) ─ StepRule    │
                │        StoppingRule (Composite)                          │
                └───────────────┬──────────────────────────────────────────┘
                                │ OracleRequest{z,k,ĝ_prev,ζ} → OracleResult
                ┌───────────────▼──────────────────────────────────────────┐
  ORÁCULO       │ oracle/ GradientOracle: Artea | FixedTolerance            │
                │         ToleranceController, Safeguards                  │
                └───────────────┬──────────────────────────────────────────┘
                                │ solveState/solveAdjoint(z, SolveControl, Workspace) → SolveReport
                ┌───────────────▼──────────────────────────────────────────┐
  SOLVER        │ problems/ Problem (EDO, Laplace…) + Workspace            │
                │ linalg/   LinearOperator, IterativeSolver (SOR, AF1/ADI,  │
                │           GMRES), Thomas (escalar e em blocos)            │
                └──────────────────────────────────────────────────────────┘
  TRANSVERSAL   instrument/  Eventos (Solver/Oracle/Iteration) → EventBus → Sinks
  PÓS-PROCESSO  io/ sinks CSV/JSON (schema versionado)  →  python/simopt_analysis
                core/ tipos básicos, erros, relógio, validação
```

**Regra de dependência** (verificável por include): `core ← linalg ← problems ← oracle ← optim ← app`. `instrument` só depende de `core`. O pós-processamento depende **apenas do formato dos dados**, nunca do código C++.

- `optim` não conhece `problems`: só vê `GradientOracle`. O IGDM-D é o mesmo para EDO, Laplace ou um problema sintético.
- `oracle` não conhece SOR, ADI nem GMRES: só vê `Problem`.
- Nenhuma camada de algoritmo faz I/O, plota ou imprime: ela emite eventos.

---

## 2. Contratos entre camadas

São esses objetos que fazem as camadas "conversarem certinho". Todos são *value objects*: imutáveis depois de construídos, validados no construtor e sem ponteiros para estado interno.

| Fronteira | Requisição | Resposta |
|---|---|---|
| optim → oracle | `OracleRequest{z, k, prevGradNorm, zeta}` | `OracleResult{grad, gradNorm, certified, OracleStats}` |
| oracle → problem | `SolveControl{tol, maxIters, initialGuess}` + `Workspace&` | `SolveReport{residual, iters, converged, seconds}` |
| problem → linalg | `LinearOperator&`, `rhs`, `x` (in/out), `SolveControl` | `SolveReport` |
| qualquer → instrument | `SolverEvent`, `OracleEvent`, `IterationEvent` | — |
| app → optim | grafo construído pelo `Builder` | `RunResult{z*, F*, history, stop, totals}` |
| sinks → pós | arquivos no `schema v1` (seção 8) | — |

Convenções fixadas uma vez em `core/`:
- `residual` é sempre `‖·‖₂` do resíduo **como definido na tese** (Cap. 2). Escalas como 1/h² ficam documentadas no `Problem`, nunca implícitas.
- Falha numérica (não convergiu, estagnou) é **dado** (`converged=false`, `certified=false`), não exceção. Exceção fica para erro de programação ou de configuração.

---

## 3. Camada de solver

### 3.1 `linalg/`: álgebra linear genérica

```cpp
namespace simopt::linalg {

class LinearOperator {                       // A, sem materializar a matriz
public:
  virtual ~LinearOperator() = default;
  virtual std::size_t size() const = 0;
  virtual void apply(const Vec& x, Vec& y) const = 0;           // y = A x
  virtual void applyTranspose(const Vec& x, Vec& y) const = 0;  // y = Aᵀ x  (adjunto)
};

class Preconditioner { public: virtual ~Preconditioner() = default;
  virtual void apply(const Vec& r, Vec& z) const = 0; };

class IterativeSolver {                      // Strategy
public:
  virtual ~IterativeSolver() = default;
  virtual SolveReport solve(const LinearOperator& A, const Vec& b,
                            Vec& x /* in: chute; out: solução */,
                            const SolveControl& ctl) = 0;
};

class Sor final   : public IterativeSolver { /* ω da eq. (2.48), salvaguarda de estagnação */ };
class Gmres final : public IterativeSolver { /* restart + pré-condicionador SOR, como na tese */ };

// Thomas: usado pelo AF1 (Alg. 3) e pelo adjunto direto (só como referência de teste)
void thomas(double a, double b, double c, const Vec& d, Vec& x);
}
```

- **O chute inicial é o argumento `x`.** O ponto de partida deixa de ser um efeito colateral de membro (`phi_`, `y_`) e vira política explícita (`SolveControl::initialGuess`), ver 3.3.
- AF1/ADI é específico do Laplace e fica em `problems/laplace/`, implementando a mesma interface `IterativeSolver` sobre um operador estruturado.

### 3.3 Política de chute inicial (o único ponto cinzento)

O chute inicial não muda o método, mas muda o número de iterações e, portanto, os tempos. Hoje cada solver faz uma coisa diferente: estado da EDO parte da interpolação linear das condições de contorno; adjunto da EDO continua do último `y_`; estado do Laplace continua do último `phi_`; GMRES do adjunto do Laplace parte de zero. O pseudocódigo do SOR na tese (Seção 2.2.3.2) inicializa com zeros.

Proposta: `InitialGuess::{Zero, BoundaryInterpolation, Previous}`, configurável por equação:
- preset `thesis`: reproduz exatamente o comportamento do código que gerou os resultados do Cap. 7 (inclusive as assimetrias acima);
- preset `recommended` (**padrão**): `Previous` para estado e adjunto nos dois problemas, **inclusive no baseline GD**, para a comparação continuar justa. O README documenta a diferença em relação ao Cap. 7.

### 3.2 `problems/`: o problema DECO da tese

```cpp
namespace simopt::problems {

class Workspace {                            // estado mutável de UMA linha de execução
public:
  virtual ~Workspace() = default;
  // concreto guarda u, ψ, buffers e caches; só o Problem que o criou o entende
};

class Problem {                              // R(z,u)=0, F(z)=f(z,u(z))
public:
  virtual ~Problem() = default;
  virtual std::string name() const = 0;
  virtual std::size_t designDim() const = 0;
  virtual std::unique_ptr<Workspace> makeWorkspace() const = 0;        // Factory Method

  virtual SolveReport solveState  (const Vec& z, const SolveControl&, Workspace&) = 0;  // ‖R‖ ≤ τR
  virtual SolveReport solveAdjoint(const Vec& z, const SolveControl&, Workspace&) = 0;  // ‖r‖ ≤ τψ
  virtual Vec    reducedGradient(const Vec& z, const Workspace&) const = 0;  // ∇zF − (∂R/∂z)ᵀψ
  virtual double objective      (const Vec& z, const Workspace&) const = 0;
};
}
```

Implementações:

```
problems/
├── ode/       SecondOrderProblem       (estado e adjunto: SOR; adjunto direto por Thomas só como referência)
├── laplace/   Laplace2DProblem         (estado: AF1 + Thomas; adjunto: GMRES pré-condicionado com restart)
└── synthetic/ QuadraticProblem         (solução e gradiente fechados: só para testar oracle/optim)
```

- O solver de cada equação é **injetado** (Strategy), mas a configuração padrão é sempre a da tese. A injeção serve para testes (referência direta, solver de mentira) e deixa o ponto de extensão pronto para o futuro.
- Sem plot, sem `getGridSize()` exposto ao otimizador e sem estado escondido: o `Problem` é reentrante, e todo estado vive no `Workspace`.
- Regularização (o `λ(z0−1)²` da EDO) vira parâmetro explícito do problema, com objetivo e gradiente no mesmo lugar.

---

## 4. Camada do oráculo

```cpp
namespace simopt::oracle {

struct OracleRequest { const Vec& z; int k; double prevGradNorm; double zeta; };
struct OracleStats   { int stateSolves, adjointSolves; long stateIters, adjointIters;
                       double stateResidual, adjointResidual, tauR, tauPsi; double seconds;
                       double stateSecPerDecade, adjointSecPerDecade;   // custo medido (para CalibratedGamma)
                       std::optional<double> dR, dPsi; };               // estimativas de D_R, D_ψ, se houver
struct OracleResult  { Vec grad; double gradNorm; bool certified; OracleStats stats; };

class GradientOracle {
public:
  virtual ~GradientOracle() = default;
  virtual OracleResult evaluate(const OracleRequest&) = 0;
  virtual double objective(const Vec& z) = 0;                // usa o último estado (sem re-solve)
};

// --- Política de tolerância do ARTEA (Strategy) ---
struct ToleranceTargets { double gamma1, gamma2; };
class ToleranceController {
public:
  virtual ~ToleranceController() = default;
  virtual ToleranceTargets targets(const OracleRequest&) = 0;
};
class FixedGamma      final : public ToleranceController { /* Seção 7.1: (60,3) no IGD; (1e-3,1e-3)/(1e-1,1e-1) no IBFGS */ };
class ScheduledGamma  final : public ToleranceController { /* Obs. 4.1, Fig. 7.10: γ1,k e γ2,k como funções de k */ };
class CalibratedGamma final : public ToleranceController { /* seção 4.1: γ = ζ·w/D̂, D̂ e w medidos online */ };

struct ToleranceSafeguards { double floorR, floorPsi, ceilR, ceilPsi; int maxStateTries, maxAdjointTries;
                             double rhoR = 0.5, rhoPsi = 0.1; };   // Obs. 4.2–4.3

class ArteaOracle final : public GradientOracle {               // Algoritmo 7 literal
public:
  ArteaOracle(problems::Problem&, std::unique_ptr<ToleranceController>,
              ToleranceSafeguards, instrument::EventBus* = nullptr);
  OracleResult evaluate(const OracleRequest&) override;
private:
  problems::Problem& problem_;
  std::unique_ptr<problems::Workspace> ws_;                     // dono de u, ψ e buffers
  // ...
};

class FixedToleranceOracle final : public GradientOracle { /* GD da Seção 7.1: τR = τψ = 1e-9, MESMOS solvers e chute inicial */ };

// Decorators
class CountingOracle;   // conta chamadas e tempo, sem mexer no oráculo real
class CheckingOracle;   // em testes: compara com o gradiente de referência e mede ‖e‖/‖∇F‖ (H.12)
}
```

Pontos de projeto:
- **Algoritmo 7 literal**, com as correções do diagnóstico: contador do laço adjunto reiniciado a cada novo estado (linha 14), piso aplicado à tolerância do solver e não ao teste de aceitação (Obs. 4.3), e teto em τ(0).
- **ζ chega pela requisição.** Quem sabe o ζ admissível é a direção (`ζ < c1'/c2'`, H.12). O `CalibratedGamma` usa esse ζ; o `FixedGamma` só o usa para validação no `Builder` e no `CheckingOracle`.
- **`certified`** é verdadeiro só quando os testes de aceitação do Algoritmo 7 passaram. Esgotar uma salvaguarda dá `false`, e isso fica registrado.
- Na re-resolução de uma mesma equação dentro do ARTEA (mesmo z, tolerância menor), o solver **continua** da aproximação anterior. É a mesma equação; só se evita jogar fora iterações já feitas.

### 4.1 `CalibratedGamma`: escolher γ pela própria teoria

A tese já diz qual γ garante a H.12: `γ1 ≤ ζ/(2D_R)` e `γ2 ≤ ζ/(2D_ψ)` (Seção 4.1, a partir da eq. 4.3). O ARTEA não muda; muda só **como se escolhe** o γ, que deixa de vir de varredura (Fig. 7.1) e passa a vir de estimativas das constantes D.

1. **ζ:** `ζ = s·c1'/c2'`, com fator de segurança s = 0,5.
2. **Divisão ótima do erro permitido entre as duas equações.** Minimizar o custo `a_R·log(1/τR) + a_ψ·log(1/τψ)` sujeito a `D_R τR + D_ψ τψ = ζ g` dá
   `γ1 = ζ·w_R / D_R`, `γ2 = ζ·w_ψ / D_ψ`, com `w_R = a_R/(a_R + a_ψ)` e `w_ψ = 1 − w_R`,
   onde `a` = segundos por década de redução do resíduo, medidos nas `SolveReport` (média móvel exponencial). Com `w_R = w_ψ = 1/2`, recupera-se exatamente a divisão da tese. A equação mais cara recebe mais folga automaticamente: é a observação da §7.2.3 virando regra.
3. **Estimar D por sondagem.** Na sonda, o oráculo calcula, no mesmo z:
   - um gradiente de referência `g*` com tolerâncias apertadas (piso);
   - um gradiente com o estado frouxo e o adjunto apertado, que dá `D̂_R = ‖g − g*‖ / ‖R‖`;
   - um gradiente com o estado apertado e o adjunto frouxo, que dá `D̂_ψ = ‖g − g*‖ / ‖r‖`.

   Isso mede o **erro real** do gradiente, não um limitante. Custo: cerca de 3 gradientes por sonda.
4. **Quando sondar:** em k = 0 e depois em k = K, 2K, 4K… (intervalos geométricos, custo total O(log k)). Sondar também quando há sinal de problema: taxa de trocas para −ĝ subindo, ou ‖∇̄F̃‖ deixando de cair.
5. **Robustez:** D̂ = máximo das últimas sondas × 2 (conservador, porque cada sonda vê só uma direção de erro), γ limitado a `[γ_min, γ_max]` e variação limitada por sonda (no máximo 10× por vez), para não oscilar.
6. **Sem sonda, sem chute cego:** se o usuário desligar as sondas, cai no `FixedGamma` com os valores da tese.

O que isso entrega: nenhuma varredura de γ por problema ou malha, H.12 satisfeita por construção (até o fator de segurança) e tolerâncias que nunca ficam travadas no teto, como aconteceu na Fig. 7.10.

---

## 5. Camada de otimização

```cpp
namespace simopt::optim {

struct IterState { int k; const Vec& z; const Vec& grad; double gradNorm; };

class DirectionRule {                                   // Strategy
public:
  virtual ~DirectionRule() = default;
  virtual Vec  propose(const IterState&) = 0;
  virtual void observeStep(const Vec& s, const Vec& y) {}   // BFGS atualiza H com o passo REAL
  virtual void reset() {}
};
class SteepestDescent final : public DirectionRule {};
class Bfgs final : public DirectionRule {
  // Fórmula da Seção 7.1: H_{k+1} = (I − ρ s yᵀ) H_k (I − ρ y sᵀ) + ρ s sᵀ, ρ = 1/(yᵀs).
  // Bfgs(std::unique_ptr<CurvaturePolicy>, std::unique_ptr<InitialScaling>, ResetPolicy)
};

// O que fazer com cada par (s, y) — Strategy. Qualquer escolha mantém H SPD, logo s = −Hĝ
// continua uma direção geral; a H.8 é garantida depois pelo H8Safeguard. A teoria não muda.
class CurvaturePolicy { public: virtual ~CurvaturePolicy() = default;
  virtual CurvatureDecision decide(const Vec& s, const Vec& y, const Mat& H, const NoiseInfo&) = 0; };
class SkipIfNotPositive final;   // preset thesis: pula se yᵀs ≤ ε‖s‖‖y‖ (só evita divisão por ~0)
class NoiseAwareSkip   final;    // padrão: pula se yᵀs ≤ κ‖s‖·ζ/(1−ζ)·(‖ĝ_k‖+‖ĝ_{k+1}‖)
class PowellDualDamping final;   // opcional: s̃ = θs + (1−θ)Hy com s̃ᵀy = 0,2·yᵀHy (forma correta para H)

class InitialScaling { public: virtual ~InitialScaling() = default; virtual double scale(const Vec& s, const Vec& y) = 0; };
class IdentityH0  final;          // preset thesis: H0 = I
class ShannoPhuaH0 final;         // padrão: antes da 1ª atualização, H0 = (sᵀy / yᵀy)·I

struct ResetPolicy { int maxConsecutiveFallbacks = 30; };   // H ← H0 após muitas trocas seguidas para −ĝ

struct H8Params { double c1p; double c2p = 1.0;
                  enum class Length { Normalize, Clip } length = Length::Normalize; double c3 = 0.0; };
class H8Safeguard final : public DirectionRule {        // Decorator: garante (5.10a)/(5.10b)
public:
  H8Safeguard(std::unique_ptr<DirectionRule> inner, H8Params);
  Vec  propose(const IterState&) override;  // 1) normaliza ‖s‖ = c2'‖ĝ‖ (ou limita a [c3, c2']‖ĝ‖)
                                            // 2) testa −ĝᵀs ≥ c1'‖ĝ‖² DEPOIS de normalizar  3) senão −ĝ
  void observeStep(const Vec& s, const Vec& y) override { inner_->observeStep(s, y); }
  double maxZeta() const { return p_.c1p / p_.c2p; }   // limite da H.12, para validação
  std::size_t fallbacks() const;                         // nº de trocas para o IGD (métrica da tese)
};

class StepRule { public: virtual ~StepRule() = default; virtual double step(int k) = 0; };
class ConstantStep; class DiminishingStep;              // H.13 e Seção 6.2.2

class StoppingRule {                                    // Composite
public:
  virtual ~StoppingRule() = default;
  virtual std::optional<StopReason> check(const IterationEvent&) = 0;
};
class GradNormBelow; class MaxIterations; class MaxTime; class Diverged; class AnyOf;

class Igdmd final {                                     // o método da tese, escrito uma vez
public:
  Igdmd(oracle::GradientOracle&, std::unique_ptr<H8Safeguard>,
        std::unique_ptr<StepRule>, std::unique_ptr<StoppingRule>,
        instrument::EventBus* = nullptr);
  RunResult run(const Vec& z0);
};
}
```

O laço inteiro do IGDM-D, que hoje tem duas cópias:

```cpp
RunResult Igdmd::run(const Vec& z0) {
  Vec z = z0, zOld, gOld; double gPrev = NaN;
  const double zeta = dir_->maxZeta();                             // limite da H.12 (validação/diagnóstico)
  for (int k = 0;; ++k) {
    auto o = oracle_.evaluate({z, k, gPrev, zeta});                // ARTEA
    IterationEvent ev{k, z, o, oracle_.objective(z)};
    bus_.publish(ev);
    if (auto why = stop_->check(ev)) return finish(z, o, *why);
    if (k > 0) dir_->observeStep(z - zOld, o.grad - gOld);         // par (s,y) do passo real, antes de propor
    Vec s = dir_->propose({k, z, o.grad, o.gradNorm});             // H.8 garantida aqui
    zOld = z; gOld = o.grad; gPrev = o.gradNorm;
    z += step_->step(k) * s;
  }
}
```

Composição dos métodos da tese:

| Método | Montagem |
|---|---|
| GD (referência) | `Igdmd(FixedToleranceOracle, H8Safeguard(SteepestDescent), ConstantStep)` |
| IGD | `Igdmd(ArteaOracle(FixedGamma{60,3}), H8Safeguard(SteepestDescent), ConstantStep)` |
| IBFGS (preset `thesis`) | `Igdmd(ArteaOracle(FixedGamma{1e-3,1e-3}), H8Safeguard(Bfgs{SkipIfNotPositive, IdentityH0}, {1e-3, 1}), ConstantStep)` |
| IBFGS (preset `recommended`) | `Igdmd(ArteaOracle(CalibratedGamma), H8Safeguard(Bfgs{NoiseAwareSkip, ShannoPhuaH0}, {0.1, 1}), ConstantStep)` |

Sobre `c1'`: a Seção 7.1 fala em `c1' = 1` junto com `c2' = 1`, o que força `s = −ĝ` (Cauchy–Schwarz). Isso precisa ser corrigido no texto. No código:
- preset `thesis`: 1e-3, como o código original;
- preset `recommended`: 0,1, isto é, ângulo de no máximo ~84° com −ĝ. Motivo: `ζ < c1'/c2'`. Com 1e-3, o ζ admissível é minúsculo, e o oráculo tem de apertar as tolerâncias ~100× mais. Com o teste feito depois de normalizar e H0 escalado, boas direções quasi-Newton passam com folga nesse ângulo. O valor final é confirmado pelo estudo da seção 14 (taxa de trocas × custo do oráculo).

---

## 6. Instrumentação (transversal)

```cpp
namespace simopt::instrument {
struct SolverEvent    { Equation eq; int k; SolveControl ctl; SolveReport rep; };
struct OracleEvent    { int k; OracleStats stats; bool certified; };
struct IterationEvent { int k; Vec z; double F, gradNorm, step; bool fallback; };

class EventSink { public: virtual ~EventSink() = default;           // Observer
  virtual void on(const SolverEvent&) {}  virtual void on(const OracleEvent&) {}
  virtual void on(const IterationEvent&) {}  virtual void on(const RunSummary&) {} };

class EventBus { public: void subscribe(EventSink&); template<class E> void publish(const E&); };
}
```

Sinks prontos: `CsvIterationSink`, `JsonRunSink`, `ConsoleProgressSink`, `NullSink`. Quer medir algo novo (por exemplo, iterações do adjunto por chamada)? Basta escrever um sink, sem tocar em algoritmo.

---

## 7. Camada de entrada

- **Config JSON** descreve o grafo inteiro. Cada componente tem `"type"` e parâmetros.
- **Registry + Factory**: cada implementação se registra por nome (`"artea"`, `"fixed_gamma"`, `"bfgs"`…). Componente novo = classe + uma linha de registro.
- **Builder** valida a configuração (tipos, faixas, ζ coerente com a H.8) **antes** de rodar.
- **ExperimentRunner** expande varreduras (`"M": [64, 72, …]`, `"repeat": 5`) e grava cada execução numa pasta própria com a config resolvida e a versão do código, para ser reproduzível.

```json
{
  "problem":   { "type": "laplace2d", "M": 64, "samples": "4(M+1)+2", "z_ref": [0, 1, -1],
                 "state_solver": { "type": "adi", "n_alpha": 5 },
                 "adjoint_solver": { "type": "gmres", "restart": 4, "precond": "sor" } },
  "oracle":    { "type": "artea",
                 "tolerance": { "type": "calibrated", "zeta_safety": 0.5, "probe": "geometric" },
                 "safeguards": { "floor": 1e-9, "rho_R": 0.5, "rho_psi": 0.1, "max_tries": 20 } },
  "preset": "recommended",
  "initial_guess": "previous",
  "optimizer": { "type": "igdmd",
                 "direction": { "type": "bfgs", "curvature": "noise_aware_skip", "h0": "shanno_phua",
                                "h8": { "c1p": 0.1, "c2p": 1.0, "length": "normalize" } },
                 "step": { "type": "constant", "t": "3.5/(ns-2)" },
                 "stop": { "grad_tol": 1e-6, "max_iters": 100000, "max_time": 3600 } },
  "z0": [0.5, 1.0, 0.25],
  "output": { "dir": "runs/laplace_ibfgs", "sinks": ["csv_iterations", "json_run"] }
}
```

CLI: `simopt run config.json`, `simopt sweep sweep.json`, `simopt check-gradient config.json`.

---

## 8. Saída e pós-processamento (figuras de publicação)

### 8.1 Separação de responsabilidades
- O C++ **só grava dados**, em formato versionado (`schema_version: 1`):
  - `run.json`: config resolvida, commit do código, compilador e flags, máquina, totais, motivo de parada;
  - `iterations.*`, `oracle.*`, `solver.*`: uma linha por evento;
  - `fields/*.bin`: campos (u, ψ) quando pedidos, em binário com cabeçalho.
- Colunas numéricas grandes vão em **binário** (Parquet via Arrow, ou HDF5) para não pesar no tempo medido; CSV fica como opção legível. Sinks com buffer, escritos no fim (ou numa thread separada), **fora do relógio** da otimização.
- Sai `gnuplot-iostream`, sai `plotComparison` do `Problem`, e o C++ deixa de depender de Boost.

### 8.2 Pacote `python/simopt_analysis`
```
python/simopt_analysis/
├── io.py            # lê o schema (valida versão), junta repetições e varreduras em DataFrames
├── stats.py         # mediana, IQR, bootstrap; reduções percentuais com IC
├── style/
│   ├── simopt.mplstyle      # estilo único da casa
│   ├── sizes.py             # larguras-alvo: coluna simples/dupla (Elsevier 90/190 mm, IEEE 3.5/7.16 in), tese A4
│   └── labels_pt.yaml / labels_en.yaml   # rótulos e símbolos (tese em PT, artigos em EN)
├── figures/         # uma função pura por tipo: convergence(), time_vs_mesh(), reduction(), gamma_map(), field()
└── reproduce/       # um script por figura do Cap. 7: fig_7_1.py … fig_7_10.py
```
CLI: `simopt-fig reproduce --all --lang pt --target thesis` ou `--target elsevier-1col`.

### 8.3 Padrão de qualidade (obrigatório em toda figura)
- **Vetorial**: PDF com fontes embutidas (`pdf.fonttype = 42`), mais PGF para LaTeX nativo e PNG 600 dpi para slides. Elementos densos (milhares de pontos, malhas) com `rasterized=True` dentro do vetor, para o PDF continuar leve.
- **Tipografia da tese**: texto em LaTeX (`text.usetex`) ou mathtext com a mesma fonte do documento; corpo 8–9 pt no tamanho final, sem redimensionar no LaTeX (a figura nasce na largura exata da coluna).
- **Cores**: paleta categórica acessível a daltônicos (Okabe–Ito) com **marcador e tracejado redundantes**, legível em impressão P&B. Campos e heatmaps em mapas perceptualmente uniformes (`cividis`/`viridis`; divergente centrado em zero para erros).
- **Estatística honesta**: tempos com repetições mostram mediana e faixa interquartil (banda ou barras), nunca uma execução isolada. Reduções percentuais com intervalo de confiança.
- **Eixos**: log onde a grandeza varia por ordens de grandeza (‖∇F‖, resíduos, tolerâncias), com ticks menores; unidades e símbolos iguais aos da tese (`τ_R`, `γ_1`, `‖∇̄F̃(z_k)‖₂`).
- **Layout**: `constrained_layout`, painéis rotulados (a), (b)…, legenda fora da área de dados quando possível, sem título dentro da figura (o título é a legenda do LaTeX).
- **Reprodutibilidade**: toda figura grava ao lado um `.json` com os runs de origem (hash da config e commit). `make figures` regenera tudo a partir de `runs/`. Testes de fumaça garantem que cada figura gera sem erro.

### 8.4 Tipos de figura previstos
| Figura | Uso |
|---|---|
| Convergência `‖∇̄F̃‖` × iteração e × tempo | comparação GD/IGD/IBFGS |
| Tempo × M com bandas, e redução percentual | Figs. 7.3, 7.4, 7.8, 7.10 |
| Mapa (γ1, γ2) de convergência/tempo | Fig. 7.1 |
| Tolerâncias τR, τψ e resíduos ao longo das iterações | diagnóstico do ARTEA |
| Iterações do solver por chamada (estado × adjunto) | assimetria da §7.2.3 |
| Campo u(x,y) com contornos + pontos de medida; erro em mapa divergente | Laplace |
| Solução ótima × referência com pontos amostrados | EDO |
| Animação da otimização (opcional, ffmpeg) | apresentações |

---

## 9. Estrutura de diretórios

```
SimOpt/
├── CMakeLists.txt  CMakePresets.json  CITATION.cff  LICENSE  README.md  CHANGELOG.md
├── include/simopt/
│   ├── core/        types.hpp, solve_control.hpp, errors.hpp, timer.hpp
│   ├── linalg/      linear_operator.hpp, iterative_solver.hpp, sor.hpp, gmres.hpp, thomas.hpp
│   ├── problems/    problem.hpp, workspace.hpp, ode/…, laplace/…, synthetic/…
│   ├── oracle/      gradient_oracle.hpp, artea.hpp, tolerance_controller.hpp, fixed_tolerance.hpp
│   ├── optim/       igdmd.hpp, direction_rule.hpp, h8_safeguard.hpp, bfgs.hpp, step_rule.hpp, stopping.hpp
│   ├── instrument/  events.hpp, event_bus.hpp, sinks.hpp
│   └── app/         config.hpp, registry.hpp, builder.hpp, experiment_runner.hpp
├── src/             (espelha include/)
├── apps/simopt/     main.cpp  (CLI)
├── configs/thesis/  ode_gd.json, ode_igd.json, ode_ibfgs.json, laplace_*.json   # Cap. 7
├── tests/
│   ├── unit/        linalg, políticas BFGS, H8Safeguard, controllers
│   ├── contract/    todo Problem: adjunto × diferenças finitas; todo Oracle: H.12 quando certified
│   ├── theory/      IGDM-D com QuadraticProblem + oráculo com erro controlado ζ‖g‖
│   └── regression/  execuções curtas com resultado de referência
├── bench/           Google Benchmark dos kernels (SOR, ADI, GMRES, estêncil)
├── python/simopt_analysis/   estilo, figuras, reproduce/
├── third_party/     (ou FetchContent: Catch2 v3, nlohmann_json)
├── docs/            arquitetura, guia "como adicionar um problema", teoria ↔ código
└── .github/workflows/  ci.yml (build + testes), docs.yml (Pages)
```

---

## 10. Padrões usados e por quê

| Padrão | Onde | Motivo |
|---|---|---|
| Strategy | IterativeSolver, ToleranceController, DirectionRule, StepRule, CurvaturePolicy, InitialScaling, InitialGuess | Variantes trocáveis por configuração (presets `thesis` e `recommended`) |
| Decorator | H8Safeguard, CountingOracle, CheckingOracle | Garantias e medições sem alterar a peça decorada |
| Composite | StoppingRule (`AnyOf`) | Critérios combináveis |
| Observer | EventBus + EventSink | Algoritmos sem I/O; métricas novas sem tocar no núcleo |
| Factory Method | `Problem::makeWorkspace()` | Cada problema cria o próprio estado opaco |
| Registry + Abstract Factory | app/ | Componentes por nome a partir do JSON |
| Builder | app/ | Validação do grafo completo antes de rodar |
| Null Object | NullSink | Elimina `if`s e flags |
| Value Object | Request/Result/Report/Settings | Contratos imutáveis e validados entre camadas |

Evitar: herança profunda, Template Method no laço, Singleton, estado global, templates na camada de algoritmo (polimorfismo virtual custa nada perto de um solve de EDP). Templates e código otimizado ficam nos kernels de `linalg/`.

---

## 11. Rastreabilidade tese ↔ código

| Tese | Código |
|---|---|
| Problema (2.x), R(z,u)=0 | `problems::Problem` |
| Método adjunto discreto (Cap. 3) | `Problem::solveAdjoint` + `reducedGradient` |
| Escolha de γ1, γ2 (eq. 4.2, Obs. 4.1); limite γ ≤ ζ/(2D) (Seção 4.1) | `FixedGamma`, `ScheduledGamma`, `CalibratedGamma` |
| ARTEA, Algoritmo 7, Obs. 4.1–4.3 | `oracle::ArteaOracle`, `ToleranceController`, `ToleranceSafeguards` |
| H.8 (5.10a/b) | `optim::H8Safeguard` |
| H.12 (ζ) | `OracleRequest::zeta`, `OracleResult::certified`, teste `CheckingOracle` |
| H.13 / Seção 6.2.2 (passos) | `ConstantStep` / `DiminishingStep` |
| IGDM-D (6.1) | `optim::Igdmd` |
| IGD, IBFGS (7.1) | composições da seção 5 + `configs/thesis/` |

---

## 12. Desempenho

Princípio: **o custo está quase todo nos solves de estado e adjunto**. O otimizador (m = 3 ou 8) e o oráculo são desprezíveis. Por isso a ordem de ataque é: (1) fazer menos iterações de solver, (2) tornar cada iteração mais barata, (3) só então micro-otimizar. A abstração fica no nível grosso (uma chamada virtual por *solve*) e nunca por elemento.

Regra do escopo: **mesmos métodos da tese, mesma matemática**. Otimiza-se como cada método é executado, nunca qual método é usado. Sempre que possível, a versão otimizada produz **os mesmos números** (mesma sequência de operações de ponto flutuante); quando a ordem de somas muda (paralelismo), a diferença fica no nível do arredondamento e é verificada por testes.

### 12.1 SOR da EDO (estado e adjunto)
- **Uma passada por iteração.** Hoje cada iteração percorre a memória 3–4 vezes: resíduo, varredura de correção, atualização e norma. Dá para fundir tudo num único laço: calcula `L_j`, a correção `c_j = (−L_j − a·c_{j−1})·ω/b`, acumula `‖L‖²` e atualiza `y_{j−2}`, que nenhum resíduo posterior usa mais. A aritmética e o resultado são idênticos ao Algoritmo do SOR da tese.
- **Sem alocação dentro do laço.** Hoje `lPhiVec` e `pxj` são vetores novos a cada iteração (`src/SecondOrderSimulator.cpp:268-271`); para M ~ 100, alocar custa mais que a conta. `p(x_j)` depende só de z: calcular uma vez por solve.
- **Teste de parada no quadrado**: comparar `‖L‖² < τ²`, sem `sqrt` por iteração.
- ω (eq. 2.48) e os coeficientes `ā, b̄, c̄` calculados uma vez por z, compartilhados entre estado e adjunto (o adjunto usa os mesmos coeficientes trocados).

### 12.2 AF1/ADI + Thomas no Laplace (estado)
- **Thomas pré-fatorado por α.** Os sistemas de linha têm coeficientes constantes (`offDiag`, `2/h² + β`) para cada valor da sequência periódica de α (n_α = 5). Hoje `scalarThomas` refatora a cada linha, a cada varredura, a cada iteração, e ainda aloca dois vetores por chamada (`src/LinearAlgebra.cpp:24-25`). Pré-calculando os multiplicadores e `1/pivô` uma vez por α na criação do problema, cada solve de linha vira só substituição direta e reversa, **sem divisões**. Mesmo resultado.
- **Thomas em lote ("batched").** Todas as linhas de uma varredura compartilham os mesmos coeficientes. Em vez de resolver uma linha por vez (o que, na varredura de linhas de uma matriz column-major, acessa memória com passo P), resolvem-se **todas as linhas juntas**, avançando coluna a coluna sobre vetores contíguos. Isso dá acesso sequencial à memória e vetorização SIMD automática, com a mesma aritmética por linha.
- **Resíduo de 5 pontos fundido**: hoje são cinco `submat` somadas com temporários e depois a norma. Um laço só calcula o resíduo e acumula `‖·‖²`.
- **OpenMP opcional** sobre as linhas nas varreduras e no resíduo, para M grande. Com número de threads fixo e registrado em `run.json`; as comparações da tese rodam com 1 thread.

### 12.3 GMRES pré-condicionado com restart (adjunto do Laplace)
- **Produto matriz-vetor sem matriz**: aplicar o estêncil diretamente, sem `arma::sp_mat` (`Tt_sparse_`, `B_sparse_`) e sua indireção de índices.
- **Base de Krylov, Hessenberg e rotações de Givens pré-alocadas** no `Workspace`; resíduo estimado pelas rotações durante o ciclo (padrão do GMRES) e resíduo verdadeiro só no fim de cada restart, como hoje. Mantêm-se restart (m = 4) e ortogonalização como estão, para não mudar a numérica.
- Pré-condicionador SOR aplicado com kernel fundido.

### 12.4 Montagem do gradiente e do objetivo
- **Gradiente reduzido sem matriz densa**: `dRdz_` é P²×m, mas só tem entradas numa linha de fronteira (Laplace). Calcular `(∂R/∂z)ᵀψ` como m somas sobre essa fronteira: de O(P²m) para O(Pm). Na EDO, idem, sem alocar `dRdzT` (8×P) a cada chamada.
- **Objetivo e lado direito do adjunto só nos pontos medidos**: hoje `(u % selected_) − Z_` cria matrizes P×P a cada avaliação. Com a lista dos n_s índices, o custo vai de O(P²) para O(n_s).

### 12.5 Oráculo e otimizador
- ARTEA sem alocações: `u`, `ψ` e buffers vivem no `Workspace`.
- Na re-resolução da **mesma** equação dentro do ARTEA (mesmo z, tolerância menor), o solver continua da aproximação anterior.
- O chute inicial entre iterações segue a política da seção 3.3 (presets `thesis` ou `recommended`).
- IGDM-D/IBFGS: m ≤ 8, custo desprezível. Ainda assim, `H y` calculado uma vez por iteração, atualização de posto 2 in-place e simetrização explícita.

### 12.6 Implementação em geral
- **Zero alocação em regime**, verificado por um contador de alocações nos testes em modo debug.
- Laços explícitos com ponteiros `__restrict` nos kernels quentes; Armadillo fica para setup e código frio.
- Classes `final` e kernels como funções internas dos solvers concretos, para o compilador eliminar chamadas virtuais e fazer inlining.
- **Antes de otimizar, medir**: perfil (perf/VTune) das execuções da tese para confirmar onde o tempo realmente está.
- **Rede de segurança**: testes de regressão que comparam, nas configurações da tese, iterações, resíduos e z* com a versão atual (iguais bit a bit onde a aritmética não muda; tolerância de arredondamento onde muda).

### 12.7 Build
- CMake com presets: `release` (`-O3`, LTO/IPO, `-DNDEBUG -DARMA_NO_DEBUG`), `native` (acrescenta `-march=native`, só para rodar localmente; nunca no pacote distribuído), `debug` + sanitizers (ASan/UBSan).
- Sem `-ffast-math` (quebra testes de NaN/Inf e reprodutibilidade); `-fno-math-errno` é seguro.
- BLAS/LAPACK otimizados (OpenBLAS/MKL) só onde há álgebra densa de verdade; no núcleo quase não há.

### 12.8 Instrumentação sem custo
- Evento sem assinante não é construído (`if (bus.wants<SolverEvent>())`).
- Sinks com buffer, escrita no fim ou em thread separada, fora do relógio.
- Medir **tempo de CPU por execução** além do tempo de parede.

### 12.9 Experimentos
- Varreduras são independentes: o `ExperimentRunner` roda execuções em paralelo (cada uma com seu `Problem`/`Workspace`, possível porque nada é global). **Para medir tempo** (comparações da tese), rodar em série, com afinidade de CPU fixa e repetições.
- Benchmarks de kernels com Google Benchmark (`bench/`) e verificação de regressão de desempenho opcional no CI.

---

## 13. Trabalho futuro (muda o método, fora do escopo atual)

| Ideia | Por que fica de fora | Ponto de extensão |
|---|---|---|
| Multigrid, CG e solvers rápidos por DST no Laplace; Thomas direto como baseline na EDO | Troca o solver da tese | `IterativeSolver` |
| Busca linear (H.14) | A tese mostra que não se aplica a DECO (F inexato) | `StepRule` |
| Oráculo por diferenças finitas (IGDM-A, Cap. 5) | Outro método (fora do escopo oráculo/IGDM-D) | `GradientOracle` |
| "Lengthening" do par (s, y) com gradientes extras, para curvatura confiável com passos pequenos | Muda o custo e o fluxo do oráculo | `CurvaturePolicy` + oráculo |

---

## 14. Decisões de projeto

Critérios, nesta ordem: (1) não alterar método nem teoria; (2) desempenho; (3) robustez sem calibração manual; (4) reprodutibilidade do Cap. 7 pelo preset `thesis`.

| Decisão | Escolha (`recommended`) | Por quê |
|---|---|---|
| Escolha de γ | `CalibratedGamma` | Usa a própria condição da tese (γ ≤ ζ/2D), elimina a varredura e corrige a divisão de erro pelo custo |
| Fator de segurança em ζ | 0,5 | Margem para o erro das estimativas de D |
| c1' (ângulo da H.8) | 0,1 | Equilíbrio entre trocas para −ĝ e o ζ admissível (custo do oráculo); confirmado no estudo abaixo |
| Comprimento da direção | Normalizar (‖s‖ = ‖ĝ‖) | Mantém o regime de passo do IGD (passo fixo calibrado por L); `Clip` fica como opção experimental |
| Teste da salvaguarda | Depois de normalizar | Antes de normalizar o teste depende da escala de H e rejeita boas direções (causa provável das trocas constantes) |
| Curvatura do BFGS | `NoiseAwareSkip` (κ = 2) | Usa a informação da H.12 para descartar pares (s, y) dominados pelo erro do gradiente; não distorce H como o amortecimento |
| Amortecimento | Desligado (Powell dual disponível) | O skip resolve a causa (ruído); o amortecimento só mascara |
| H0 | Shanno–Phua | Corrige a escala de H em problemas mal escalados (EDO), padrão na literatura de quasi-Newton |
| Reinício de H | Após 30 trocas seguidas | Mantém a heurística atual, agora documentada e configurável |
| Chute inicial | `Previous` em todas as equações, inclusive no GD | Desempenho com comparação justa |
| `certified = false` | Registrar e seguir; modo estrito opcional para parar | Segue a Obs. 4.3 (salvaguarda numérica), mas fica visível |
| Paralelismo | 1 thread por execução; varreduras em paralelo | Tempos comparáveis com a tese; throughput nos experimentos |

**Estudo de validação** (antes de fixar os padrões; vira `configs/studies/` e figuras no pós-processamento):
1. Reproduzir o Cap. 7 com o preset `thesis` (regressão: mesmas iterações e tempos na mesma ordem).
2. Ablação, uma mudança por vez sobre o `thesis`: teste da H.8 depois de normalizar → H0 Shanno–Phua → `NoiseAwareSkip` → `Previous` → `CalibratedGamma`. Medir tempo, iterações, solves, trocas para −ĝ e certificação.
3. Varredura de c1' ∈ {1e-3, 1e-2, 0,1, 0,3} com `CalibratedGamma`: escolher o c1' de menor tempo total.
4. Conferir em todas as execuções o gradiente exato no ponto final (para evitar convergência falsa).

## Atualizações após a implementação

* `StepRule` ganhou o tipo `theory`: `t = θ · 2c1/(c2² L)` (Thm. 6.4 + H.13), com `L` estimado pela
  Hessiana de F (`oracle/curvature`) e reestimado em k = 100, 400, … quando F não é quadrática
  (`Problem::constantHessian()`); ver `docs/PARAMETERS.md`, E06.
* `CalibratedGamma` corrige a escala de D com o erro medido no próprio run (realimentação), mas
  ainda estima D: H.12 falha em parte das iterações (E08). Por isso o padrão passou a ser o
  `CertifiedGamma` (`oracle/certified_gamma`): o problema fornece as constantes exatas da cota do
  erro (`Problem::errorConstants`), com `‖∇̄F̃ − ∇F‖ ≤ D_R‖R‖ + D_ψ‖r‖` para quaisquer resíduos, e
  γ = ẑ·w/D com ẑ = ζ/(1+ζ) faz H.12 valer em toda iteração certificada. No Laplace as constantes
  independem de z (calculadas uma vez); na EDO dependem de z e, entre recálculos, são majoradas por
  cotas de perturbação rigorosas (`ErrorConstants::near`). Ver `docs/PARAMETERS.md`, E09–E09d.
* GMRES: Arnoldi por Gram–Schmidt clássico duas vezes (CGS2) com varredura fundida; reduções com
  quatro acumuladores. AF1: resoluções de coluna intercaladas de quatro em quatro.
* O preset `recommended` é o padrão; todos os seus valores vêm dos estudos em `experiments/`.
* Divisão do orçamento de erro do γ certificado (`cost_split`): o padrão `work` usa o trabalho
  contado pelos solvers (`SolveReport::work`, em flops, com peso de latência nas recorrências de
  Thomas do pré-condicionador do GMRES) em vez do tempo de relógio; o run fica determinístico
  (mesmo número de iterações em toda repetição). `measured` e `equal` continuam disponíveis.
* Instantâneos para animação: `output.snapshots = n` liga o `SnapshotRecorder` (um `EventSink`),
  que guarda z e o estado u em k = 0, round(10^(j/n)) e na última iteração, em
  `snapshots.csv`. Só copia vetores nessas iterações; com `n = 0` (padrão) não é assinado.
* Pós-processamento implementado (`python/simopt_analysis`): `style.py` (LaTeX via `text.usetex`
  com Latin Modern e amsmath, Okabe–Ito com marcador e tracejado redundantes, PDF vetorial + PNG
  600 dpi; sem LaTeX instalado cai para mathtext), `figures.py` (convergência, grade tese ×
  recommended, custo por parte, tolerâncias do ARTEA, soluções, razão da H.12, estudos de
  parâmetros), `animate.py` (vídeo MP4 1080p e GIF da otimização: linha do tempo por comprimento
  de arco e log k com suavização, zoom suave no Laplace) e `experiments/make_figures.py`, que
  regenera todas as figuras de `docs/figures` e os vídeos de `docs/media`.
* Divergências do plano, como está no código:
  * Padrão C++23 (desde a versão 3; a 2.0.0 usava C++17); núcleo numérico sem dependências; `nlohmann_json` só na camada de
    aplicação; Catch2 v3 nos testes (ambos achados no sistema ou baixados pelo CMake).
  * Saída em JSON + CSV (`run.json`, `iterations.csv`, `measurements.csv`, `field_*.csv`,
    `snapshots.csv`), escrita fora do relógio da otimização; não há Parquet/HDF5 nem `fields/*.bin`.
  * Camada de entrada em três arquivos: `src/app/presets.cpp` (padrões dos presets),
    `src/app/config.cpp` (overrides, merge patch e registro de chaves conhecidas: chave desconhecida
    é erro, com sugestão da mais próxima) e `src/app/builder.cpp` (grafo de objetos de um run).
    Não há registry/factory genérico: os tipos são poucos e o builder os escolhe por nome.
  * Árvore real: `include/simopt/{core,linalg,problems,oracle,optim,instrument,app}`, `src/` espelhando,
    `apps/simopt` (CLI), `configs/{thesis,recommended}`, `tests/` (Catch2, um arquivo por camada, com
    os testes de contrato e de teoria dentro deles), `bench/` (micro-benchmarks próprios, sem Google
    Benchmark), `experiments/` (estudos E01–E10, validação e galeria), `python/` (pacote e testes) e
    `legacy/` (código original, só para referência).
  * Pacote Python: `io.py`, `style.py`, `figures.py`, `animate.py`, `sweep.py` e `__main__.py`
    (`simopt-analysis summary|plot|animate`); figuras do README regeneradas por
    `experiments/make_figures.py`. Testes em `python/tests` (unidades sem executável; ponta a ponta com
    `SIMOPT_EXE`).
  * Integração contínua: `.github/workflows/ci.yml` (Linux GCC e Clang em Release, GCC Debug com
    sanitizers, Windows MinGW-w64; testes C++ e Python).
* Versão 3 (depois do primeiro lançamento público):
  * O contrato do problema é um conceito (`simopt::ReducedProblem`, `reduced_problem.hpp`): um tipo
    simples com o próprio estado, solvers e adjunto, sem classe base; o `ProblemAdapter` apaga o
    tipo para o motor (uma chamada virtual por solve). Membros opcionais, detectados em tempo de
    compilação, dão γ certificado (`errorConstants`), solves diretos (`solveExact`), o passo exato
    da H.13 (`constantHessian`), campos e medidas, dados ruidosos (`setData`, `predictions`).
  * Uma galeria de seis problemas inversos (`examples/gallery`) escritos contra esse contrato e
    registrados como tipos de problema da linha de comando (`apps/simopt/gallery.cpp`).
  * Gradientes exatos por solver direto: `Problem::solveExact` para gradientes de referência,
    verificações e o oráculo `direct` (`OracleOptions::Kind::Direct`, estudo E11);
    `simopt::taylorTest`.
  * Dados ruidosos e regularização (`inverse.hpp`): `addNoise`, o invólucro `problems::Tikhonov`
    (as constantes do erro se mantêm, então o γ certificado continua valendo), a parada pela
    discrepância e o α de Morozov (`discrepancyPrinciple`); estudo E12.
  * Módulo Python `simopt` (`python/bindings`, nanobind): a biblioteca, os problemas por nome, a
    camada de configuração e problemas escritos em Python (duck typing, envolvidos por um
    `Problem` que chama o Python de volta); o run libera o GIL.
