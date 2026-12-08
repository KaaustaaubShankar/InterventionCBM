/* InterventionCBM — interactive test-time intervention demo.
   A toy concept bottleneck: the C->Y head is nearest-prototype over concepts.
   Correcting a mispredicted concept (pred -> truth) can flip the species. */

(function () {
  "use strict";

  var TRUE_SPECIES = "Glaucous-winged Gull";
  var ALT_SPECIES = "Herring Gull";

  // g = value for the true bird (Glaucous), h = value for the alternative (Herring),
  // pred = the model's initial reading. A concept is "mispredicted" when pred !== g.
  var CONCEPTS = [
    { id: "wing",      label: "Wing colour: grey",        g: 1, h: 1, pred: 1 },
    { id: "undertail", label: "Under-tail colour: white", g: 1, h: 0, pred: 0 },
    { id: "wingtip",   label: "Wing-tip colour: white",   g: 1, h: 0, pred: 0 },
    { id: "eye",       label: "Eye: pale",                g: 1, h: 0, pred: 0 },
    { id: "legs",      label: "Leg colour: pink",         g: 1, h: 1, pred: 1 },
    { id: "size",      label: "Size: large",              g: 1, h: 1, pred: 1 }
  ];

  // current value shown for each concept (starts at the model's prediction)
  var state = {};
  CONCEPTS.forEach(function (c) { state[c.id] = c.pred; });

  var listEl   = document.getElementById("concept-list");
  var nameEl   = document.getElementById("pred-name");
  var fillEl   = document.getElementById("pred-fill");
  var confEl   = document.getElementById("pred-conf");
  var statusEl = document.getElementById("pred-status");
  var countEl  = document.getElementById("corrected-count");
  if (!listEl) { return; }

  function scores() {
    var sg = 0, sh = 0;
    CONCEPTS.forEach(function (c) {
      if (state[c.id] === c.g) { sg++; }
      if (state[c.id] === c.h) { sh++; }
    });
    return { g: sg, h: sh };
  }

  function correctedCount() {
    // mispredicted concepts (pred !== g) that the user has set to the true value
    return CONCEPTS.filter(function (c) {
      return c.pred !== c.g && state[c.id] === c.g;
    }).length;
  }

  function render() {
    // concept rows
    listEl.innerHTML = "";
    CONCEPTS.forEach(function (c) {
      var wrong = state[c.id] !== c.g;          // currently disagrees with truth
      var fixable = c.pred !== c.g;             // was mispredicted by the model
      var li = document.createElement("li");
      li.className = "concept" + (wrong ? " is-wrong" : " is-ok");

      var mark = document.createElement("span");
      mark.className = "concept-mark";
      mark.textContent = wrong ? "✗" : "✓"; // ✗ / ✓

      var text = document.createElement("span");
      text.className = "concept-text";
      text.textContent = c.label;

      li.appendChild(mark);
      li.appendChild(text);

      if (fixable) {
        var btn = document.createElement("button");
        btn.type = "button";
        btn.className = "concept-btn";
        var corrected = state[c.id] === c.g;
        btn.textContent = corrected ? "Undo" : "Correct";
        btn.addEventListener("click", function () {
          state[c.id] = corrected ? c.pred : c.g;
          render();
        });
        li.appendChild(btn);
      }
      listEl.appendChild(li);
    });

    // prediction via softmax over the two prototype match scores
    var s = scores();
    var eg = Math.exp(s.g), eh = Math.exp(s.h);
    var pg = eg / (eg + eh);
    var winGlaucous = s.g >= s.h;
    var winnerName = winGlaucous ? TRUE_SPECIES : ALT_SPECIES;
    var winnerConf = Math.round(100 * (winGlaucous ? pg : 1 - pg));
    var correct = winGlaucous; // true species is Glaucous

    nameEl.textContent = winnerName;
    fillEl.style.width = winnerConf + "%";
    confEl.textContent = winnerConf + "% confidence";
    document.getElementById("cbm-demo").classList.toggle("is-correct", correct);
    document.getElementById("cbm-demo").classList.toggle("is-wrong", !correct);
    statusEl.textContent = correct ? "✓ matches the true species" : "✗ wrong species";
    countEl.textContent = String(correctedCount());
  }

  document.getElementById("correct-all").addEventListener("click", function () {
    CONCEPTS.forEach(function (c) { state[c.id] = c.g; });
    render();
  });
  document.getElementById("reset-demo").addEventListener("click", function () {
    CONCEPTS.forEach(function (c) { state[c.id] = c.pred; });
    render();
  });

  render();
})();
