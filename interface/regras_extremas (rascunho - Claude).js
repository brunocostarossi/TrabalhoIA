// Regras para estados extremos do round, aplicadas antes do modelo do simulador.
//
// O Gradient Boosting aprende com exemplos frequentes e erra em estados raros ou
// impossíveis, em que a regra do jogo decide o resultado. Exemplos (modelo puro):
//   - T todos mortos, bomba plantada, 1 s restante: 67% CT (na base, 2 de 16 a 5 de 22, ~13-23%)
//   - T todos mortos sem bomba: 72% a 88% CT (no jogo o round já acabou: 100% CT)
//   - CT todos mortos, 1 T com 10 de vida: 23% CT (no jogo o round já acabou: 0% CT)
//
// Regras:
//   1. CT todos mortos                 -> 0% CT (o round termina com vitória do T)
//   2. T todos mortos, sem bomba       -> 100% CT (o round termina com vitória do CT)
//   3. T todos mortos, bomba plantada  -> taxa observada na base (csgo_round_snapshots.csv,
//      com a correção de rótulos do passo 1), por faixa de tempo e por haver ou não kit.
//      Desarmar leva 5 s com kit e 10 s sem kit; abaixo disso o CT só vence se o
//      desarme já tiver começado, o que a base não informa.
// Nos demais casos, vale a probabilidade do modelo.
(function () {
  "use strict";

  // [tempo máximo da faixa (s), vitórias do CT, fotos] medidos na base
  const COM_KIT = [[3, 5, 22], [5, 23, 30], [10, 80, 81], [Infinity, 680, 680]];
  const SEM_KIT = [[3, 2, 16], [6, 16, 23], [10, 27, 37], [Infinity, 276, 276]];

  function faixa(tabela, tempo) {
    return tabela.find(([limite]) => tempo <= limite);
  }

  // Retorna { prob, texto } quando uma regra se aplica, ou null.
  function regra(estado) {
    if (estado.ct.vivos === 0) {
      return { prob: 0, texto: "Regra do jogo: todos os CTs morreram, então o round termina com vitória do T." };
    }
    if (estado.t.vivos > 0) return null;
    if (!estado.bomba) {
      return { prob: 1, texto: "Regra do jogo: todos os Ts morreram sem plantar a bomba, então o round termina com vitória do CT." };
    }
    const comKit = (estado.ct.kits || 0) > 0;
    const [, ct, n] = faixa(comKit ? COM_KIT : SEM_KIT, estado.tempo);
    const desarme = comKit ? "5 s com kit" : "10 s sem kit";
    return {
      prob: ct / n,
      texto: `Todos os Ts morreram com a bomba plantada (desarmar leva ${desarme}). ` +
        `Nesta situação, a base registra ${ct} vitórias do CT em ${n} fotos; essa taxa substitui o modelo, ` +
        `que erra em casos raros como este.`,
    };
  }

  const original = window.Placar.probabilidadeCT;
  window.Placar.probabilidadeCT = function (modelo, estado) {
    const r = regra(estado);
    return r ? r.prob : original(modelo, estado);
  };
  window.Placar.regraExtrema = regra;
})();
