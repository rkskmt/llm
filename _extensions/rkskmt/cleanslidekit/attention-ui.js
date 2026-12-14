/* attention-ui.js: the lines of the network lecture index under
   `network-lines: attention` (card-grid.lua adds `.attention` to the
   `.lectures.network`; the columns and nodes are the network layout's).

   The lines are causal attention: each lecture attends to itself and to
   every lecture before it, never to a later one, and the weights of one
   lecture sum to 1. A line joins each lecture to each earlier one, as wide
   and as dark as its weight. Within a column the line bows out to the left
   of the nodes; between columns it leaves the earlier node past the end of
   its label, as in the network layout, and curves into the later node.

   The weights are made up. They are not computed from the decks: a softmax
   over scores that copy what heads of a trained model often do. A lecture
   attends to itself, to the lecture just before it and to lectures of its
   own category, less to lectures further back, plus a fixed pseudo-random
   term for each pair of labels, so the pattern stays the same on every
   visit and on the index and the handouts page alike.

   Hovering or keyboard-focusing a node fires it: its lines to the earlier
   lectures light up (.attn-lit), with dashes (.net-flow) running from them
   into it, those lectures light up as far as their weights go, each
   showing its weight, and everything else recedes. Under the stacked phone
   layout custom.css hides the SVG, no geometry is kept, and nothing fires. */
(function () {
  'use strict';

  var roots = document.querySelectorAll('.lectures.network.attention');
  if (!roots.length) return;

  var SVG_NS = 'http://www.w3.org/2000/svg';

  // Score terms of the made-up head, and the softmax temperature.
  var SELF = 0.6;
  var PREVIOUS = 1.1;
  var SAME_CATEGORY = 0.8;
  var DISTANCE = 1.6;   // over the whole sequence
  var PAIR = 1.6;       // range of the per-pair term
  var TEMPERATURE = 0.8;
  // The weight drawn at full strength. Most weights are far below it, and a
  // gamma under 1 keeps the small ones visible.
  var FULL_SHADE = 0.6;
  var GAMMA = 0.6;
  // Delay before the first earlier lecture lights up, and between the next.
  var DELAY = 40;
  var STAGGER = 24;

  // A fixed number in [0, 1) for an ordered pair of labels (FNV-1a with a
  // final mix).
  function pairNoise(query, key) {
    var text = query + '\u0000' + key;
    var h = 2166136261;
    for (var i = 0; i < text.length; i++) {
      h ^= text.charCodeAt(i);
      h = Math.imul(h, 16777619);
    }
    h ^= h >>> 15;
    h = Math.imul(h, 2246822507);
    h ^= h >>> 13;
    return (h >>> 0) / 4294967296;
  }

  // The weights of lecture i on lectures 0 … i (the causal mask leaves out
  // the rest). They sum to 1; the last one is its weight on itself.
  function weights(tokens, i) {
    var q = tokens[i];
    var scores = [];
    for (var j = 0; j <= i; j++) {
      var k = tokens[j];
      var s = (j === i ? SELF : 0) +
        (j === i - 1 ? PREVIOUS : 0) +
        (k.layer === q.layer ? SAME_CATEGORY : 0) -
        DISTANCE * (i - j) / tokens.length +
        PAIR * (pairNoise(q.label, k.label) - 0.5);
      scores.push(s / TEMPERATURE);
    }
    var max = Math.max.apply(null, scores);
    var exps = scores.map(function (s) { return Math.exp(s - max); });
    var sum = exps.reduce(function (a, b) { return a + b; }, 0);
    return exps.map(function (e) { return e / sum; });
  }

  function shadeOf(weight) {
    return Math.pow(Math.min(1, weight / FULL_SHADE), GAMMA).toFixed(3);
  }

  // "0.33" -> ".33"
  function formatWeight(weight) {
    return weight.toFixed(2).replace(/^0/, '');
  }

  function numberedGroups(root) {
    return Array.prototype.filter.call(
      root.querySelectorAll(':scope > .lec-group'),
      function (group) { return !group.querySelector('.grid.app'); }
    );
  }

  function addPath(svg, className, d) {
    var path = document.createElementNS(SVG_NS, 'path');
    path.setAttribute('class', className);
    if (d) path.setAttribute('d', d);
    svg.appendChild(path);
    return path;
  }

  // Node geometry in the root's own (unscaled) coordinates. The number
  // circle is the link's ::before. A node may stack its circle over its
  // label (flex column): the output node always, every node in the compact
  // layout. A line then leaves the node past the circle instead of the
  // label, and, except at the output node, enters at the column's edge and
  // runs level with the circle to it, so it stays above the labels.
  function measure(link, box, k, group) {
    var r = link.getBoundingClientRect();
    var g = group.getBoundingClientRect();
    var left = (r.left - box.left) / k;
    var top = (r.top - box.top) / k;
    var width = r.width / k;
    var dot = getComputedStyle(link, '::before');
    var size = parseFloat(dot.width);
    var stacked = getComputedStyle(link).flexDirection === 'column';
    var dotLeft = stacked ? left + (width - size) / 2 : left;
    var colLeft = (g.left - box.left) / k;
    return {
      y: stacked ? top + parseFloat(dot.height) / 2 : top + r.height / k / 2,
      inX: dotLeft - 3,
      inEdge: stacked && !group.querySelector('.sec.output') ? colLeft : null,
      out: stacked ? dotLeft + size + 4 : left + width + 4,
      colLeft: colLeft,
      colRight: (g.right - box.left) / k
    };
  }

  // The path from an earlier node a into a later node b.
  function edgePath(a, b, sameColumn, gap) {
    var f = function (v) { return v.toFixed(1); };
    if (sameColumn) {
      var dy = b.y - a.y;
      var x = Math.min(a.colLeft, a.inX) - Math.min(gap * 0.8, 6 + dy * 0.12);
      return 'M' + f(a.inX) + ' ' + f(a.y) +
        'C' + f(x) + ' ' + f(a.y) + ' ' + f(x) + ' ' + f(b.y) + ' ' + f(b.inX) + ' ' + f(b.y);
    }
    var fanX = Math.max(a.out, a.colRight);
    var endX = b.inEdge === null ? b.inX : b.inEdge;
    var mid = (endX - fanX) / 2;
    var d = 'M' + f(a.out) + ' ' + f(a.y) + 'H' + f(fanX) +
      'C' + f(fanX + mid) + ' ' + f(a.y) + ' ' + f(endX - mid) + ' ' + f(b.y) + ' ' + f(endX) + ' ' + f(b.y);
    return b.inEdge === null ? d : d + 'H' + f(b.inX);
  }

  function setUp(root) {
    var tokens = [];
    numberedGroups(root).forEach(function (group, layer) {
      group.querySelectorAll('.grid li > a').forEach(function (link) {
        var badge = document.createElement('span');
        badge.className = 'attn-weight';
        badge.setAttribute('aria-hidden', 'true');
        link.appendChild(badge);
        tokens.push({ link: link, group: group, layer: layer, label: link.textContent.trim(), badge: badge });
      });
    });
    if (!tokens.length) return;
    var index = new Map();
    tokens.forEach(function (t, i) {
      index.set(t.link, i);
      t.weights = weights(tokens, i);
    });

    var svg = document.createElementNS(SVG_NS, 'svg');
    svg.setAttribute('class', 'net-lines');
    svg.setAttribute('aria-hidden', 'true');
    var base = document.createElementNS(SVG_NS, 'g');
    var lit = document.createElementNS(SVG_NS, 'g');
    svg.appendChild(base);
    svg.appendChild(lit);
    root.insertBefore(svg, root.firstChild);

    var nodes = null;   // geometry, while the lines are drawn
    var gap = 0;
    var hot = null;

    function edge(j, i) {
      return edgePath(nodes[j], nodes[i], tokens[j].layer === tokens[i].layer, gap);
    }

    function clear() {
      if (hot === null) return;
      root.classList.remove('net-firing');
      tokens.forEach(function (t) {
        t.link.classList.remove('net-hot', 'net-on');
        t.link.style.removeProperty('--net-delay');
        t.link.style.removeProperty('--attn-shade');
        t.badge.textContent = '';
      });
      lit.textContent = '';
      hot = null;
    }

    function drawSignal() {
      lit.textContent = '';
      var q = tokens[hot];
      for (var j = 0; j < hot; j++) {
        var d = edge(j, hot);
        var shade = shadeOf(q.weights[j]);
        addPath(lit, 'attn-lit', d).style.setProperty('--attn-shade', shade);
        addPath(lit, 'net-flow attn-flow', d).style.setProperty('--attn-shade', shade);
      }
    }

    function fire(i) {
      if (i === hot) return;
      clear();
      if (!nodes) return;
      hot = i;
      var q = tokens[i];
      root.classList.add('net-firing');
      q.link.classList.add('net-hot');
      for (var j = i - 1; j >= 0; j--) {
        var key = tokens[j];
        key.link.style.setProperty('--net-delay', (DELAY + (i - 1 - j) * STAGGER) + 'ms');
        key.link.style.setProperty('--attn-shade', shadeOf(q.weights[j]));
        key.link.classList.add('net-on');
        key.badge.textContent = formatWeight(q.weights[j]);
      }
      drawSignal();
    }

    function draw() {
      base.textContent = '';
      nodes = null;
      var box = root.getBoundingClientRect();
      if (getComputedStyle(svg).display === 'none' || !box.width) {
        clear();
        return;
      }
      var k = box.width / root.offsetWidth;
      nodes = tokens.map(function (t) { return measure(t.link, box, k, t.group); });
      gap = parseFloat(getComputedStyle(root).columnGap) || 0;
      tokens.forEach(function (q, i) {
        for (var j = 0; j < i; j++) {
          addPath(base, 'attn-edge', edge(j, i)).style.setProperty('--attn-shade', shadeOf(q.weights[j]));
        }
      });
      if (hot !== null) drawSignal();
    }

    function rowOf(target) {
      var link = target && target.closest ? target.closest('.grid li > a') : null;
      return link && index.has(link) ? index.get(link) : null;
    }

    root.addEventListener('mouseover', function (e) {
      var i = rowOf(e.target);
      if (i !== null) fire(i);
    });
    root.addEventListener('mouseout', function (e) {
      if (hot !== null && rowOf(e.relatedTarget) !== hot) clear();
    });
    root.addEventListener('focusin', function (e) {
      var i = rowOf(e.target);
      if (i !== null && e.target.matches(':focus-visible')) fire(i);
    });
    root.addEventListener('focusout', clear);
    // A page restored by the Back button must not come back mid-signal.
    window.addEventListener('pagehide', clear);

    // Fires on first layout, window resizes, and when a hidden term tab opens.
    var observer = new ResizeObserver(draw);
    observer.observe(root);
    numberedGroups(root).forEach(function (group) { observer.observe(group); });
    document.fonts.ready.then(draw);
  }

  roots.forEach(setUp);
})();
