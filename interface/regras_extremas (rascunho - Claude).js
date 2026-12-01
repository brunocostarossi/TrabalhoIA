// Regras para estados extremos do round, aplicadas antes do modelo do simulador.
//
// O Gradient Boosting aprende com exemplos frequentes e erra em estados raros ou
// impossíveis, em que a regra do jogo decide o resultado. Exemplos (modelo puro):
//   - T todos mortos, bomba plantada, 1 s restante: 67% CT (na base, 2 de 16 a 5 de 22, ~13-23%)
//   - T todos mortos sem bomba: 72% a 88% CT (no jogo o round já acabou: 100% CT)
//   - CT todos mortos, 1 T com 10 de vida: 23% CT (no jogo o round já acabou: 0% CT)
//   - 5 contra 5, sem bomba, 1 s restante: ~50% CT, a mesma chance que com 115 s
//     (na base, com até 3 s e sem bomba, o CT venceu 16 de 17 fotos)
//
// Regras:
//   1. CT todos mortos                 -> 0% CT (o round termina com vitória do T)
//   2. T todos mortos, sem bomba       -> 100% CT (o round termina com vitória do CT)
//   3. T todos mortos, bomba plantada  -> taxa observada na base (csgo_round_snapshots.csv,
//      com a correção de rótulos do passo 1), por faixa de tempo e por haver ou não kit.
//      Desarmar leva 5 s com kit e 10 s sem kit; abaixo disso o CT só vence se o
//      desarme já tiver começado, o que a base não informa.
//   4. Os dois times vivos, sem bomba, menos de 6 s restantes -> transição entre a taxa da
//      base e o modelo. Se o tempo acaba sem bomba plantada, o CT vence, e plantar leva cerca
//      de 3 s; sem bomba, o modelo quase ignora o relógio (5 contra 5 dá ~50% com 1 s ou 115 s).
//      - até 3 s: taxa observada na base, 16 vitórias do CT em 17 fotos. O T não tem tempo de
//        começar e terminar um plantio; só vence se já estiver plantando ou matar todos os CTs.
//      - de 3 a 6 s: mistura linear, com peso (6 − tempo) / 3 na taxa e o resto no modelo.
//      - o relógio só favorece o CT, então o resultado nunca fica abaixo do modelo
//        (ex.: 3 CTs contra 1 T, em que o modelo já dá mais que 94%).
//      - 6 s ou mais: só o modelo. Ali ele já concorda com a base (5 a 7 s, T com 1 jogador a
//        mais: CT venceu 26% na base, 22% no modelo; 2 ou mais a mais: 0% e 3%).
//      O fim da transição em 6 s foi o que melhor se ajustou às 461 fotos sem bomba com até
//      10 s na base (perda logarítmica 0,2731, contra 0,2760 terminando em 7 s e 0,3054 em 10 s).
//      Com o T em vantagem e menos de 5 s, a base quase não tem fotos (2), então a forma da
//      transição nesse trecho é uma hipótese baseada na regra do jogo.
//   5. Os dois times vivos, bomba plantada, tempo menor que o do desarme (até 5 s com kit,
//      até 10 s sem kit) -> taxa observada na base: 3 de 401 fotos com kit, 1 de 943 sem kit.
//      Com a bomba plantada, matar os Ts não basta: o CT só vence se terminar o desarme, o que
//      aqui exige que ele já tenha começado. O modelo acerta a média (~1%), mas caso a caso vai
//      de 0,1% a 82%, inclusive em situações impossíveis sem kit.
// Nos demais casos, vale a probabilidade do modelo.
(function () {
  "use strict";

  // [tempo máximo da faixa (s), vitórias do CT, fotos] medidos na base
  const COM_KIT = [[3, 5, 22], [5, 23, 30], [10, 80, 81], [Infinity, 680, 680]];
  const SEM_KIT = [[3, 2, 16], [6, 16, 23], [10, 27, 37], [Infinity, 276, 276]];
  // Os dois times vivos, sem bomba, até 3 s: [vitórias do CT, fotos]
  const FIM_SEM_BOMBA = [16, 17];
  const FIM_TRANSICAO = 6; // s: a partir daqui, sem bomba, vale só o modelo
  // Os dois times vivos, bomba plantada, tempo menor que o do desarme: [vitórias do CT, fotos]
  const BOMBA_SEM_TEMPO = { kit: [5, 3, 401], semKit: [10, 1, 943] }; // [limite (s), ct, n]

  function faixa(tabela, tempo) {
    return tabela.find(([limite]) => tempo <= limite);
  }

  // Retorna { prob, texto } quando uma regra se aplica, ou null. Com "peso" < 1, a chance final
  // é peso * prob + (1 - peso) * modelo.
  function regra(estado) {
    if (estado.ct.vivos === 0) {
      return { prob: 0, texto: "Regra do jogo: todos os CTs morreram, então o round termina com vitória do T." };
    }
    if (estado.t.vivos > 0 && estado.bomba) {
      const comKit = (estado.ct.kits || 0) > 0;
      const [limite, ct, n] = comKit ? BOMBA_SEM_TEMPO.kit : BOMBA_SEM_TEMPO.semKit;
      if (estado.tempo > limite) return null;
      const pct = (100 * ct / n).toLocaleString("pt-BR", { maximumFractionDigits: 1 });
      return {
        prob: ct / n,
        texto: `Bomba plantada e ${Math.ceil(estado.tempo)} s restantes: desarmar leva ${limite} s ${comKit ? "com" : "sem"} kit, ` +
          "então o CT só vence se o desarme já tiver começado (matar os Ts não basta). " +
          `Nesta situação, a base registra ${ct} vitória${ct > 1 ? "s" : ""} do CT em ${n} fotos (${pct}%); ` +
          "essa taxa substitui o modelo, que varia muito caso a caso aqui.",
      };
    }
    if (estado.t.vivos > 0) {
      if (estado.tempo >= FIM_TRANSICAO) return null;
      const [ct, n] = FIM_SEM_BOMBA;
      const peso = Math.min(1, (FIM_TRANSICAO - estado.tempo) / (FIM_TRANSICAO - 3));
      const base = "O tempo está acabando sem a bomba plantada: se o relógio zerar, o CT vence, e plantar leva cerca de 3 s. " +
        `Com até 3 s restantes e sem bomba, a base registra ${ct} vitórias do CT em ${n} fotos.`;
      return {
        prob: ct / n,
        peso,
        texto: peso >= 1
          ? `${base} Essa taxa substitui o modelo, que ignora o relógio quando a bomba não está plantada.`
          : `${base} Entre 3 e 6 s, a chance passa aos poucos dessa taxa para a do modelo ` +
            `(aqui, ${Math.round(peso * 100)}% taxa e ${Math.round((1 - peso) * 100)}% modelo), porque o T ainda pode plantar a tempo.`,
      };
    }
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
    if (!r) return original(modelo, estado);
    if (r.peso === undefined) return r.prob;
    // Regra 4: o relógio acabando sem bomba só favorece o CT, então ela nunca baixa a chance do modelo.
    const pModelo = original(modelo, estado);
    return Math.max(pModelo, r.peso * r.prob + (1 - r.peso) * pModelo);
  };
  window.Placar.regraExtrema = regra;
})();
