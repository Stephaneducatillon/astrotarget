/* Lecture au point du circuit (F2) et replay (F10) — exécutés dans le navigateur
 * pour un survol sans aller-retour serveur. */
(function () {
  "use strict";

  function plotEl(id) {
    var host = document.getElementById(id);
    return host ? host.querySelector(".js-plotly-plot") : null;
  }

  function nearestIndex(arr, v) {
    var lo = 0, hi = arr.length - 1;
    while (hi - lo > 1) {
      var mid = (lo + hi) >> 1;
      if (arr[mid] < v) lo = mid; else hi = mid;
    }
    return Math.abs(arr[lo] - v) <= Math.abs(arr[hi] - v) ? lo : hi;
  }

  function fmtDelta(v, isRef) {
    if (isRef) return "réf.";
    return (v >= 0 ? "+" : "−") + Math.abs(v).toFixed(3) + " s";
  }

  function esc(s) {
    return String(s).replace(/[&<>"]/g, function (c) {
      return { "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c];
    });
  }

  function renderReadout(data, i) {
    var el = document.getElementById("readout");
    if (!el) return;
    var rows = data.drivers.map(function (d, k) {
      return "<tr>" +
        '<td class="ro-drv"><span class="swatch" style="background:' + esc(d.color) + '"></span>' + esc(d.code) + "</td>" +
        '<td class="mono">' + d.speed[i] + "</td>" +
        '<td class="mono">' + d.gear[i] + "</td>" +
        '<td><div class="bar"><div style="width:' + d.throttle[i] + '%"></div></div></td>' +
        '<td class="' + (d.brake[i] ? "on-brake" : "off") + '">' + (d.brake[i] ? "●" : "○") + "</td>" +
        '<td class="' + (d.drs[i] ? "on-drs" : "off") + '">' + (d.drs[i] ? "OUV" : "—") + "</td>" +
        '<td class="mono ' + (k === 0 ? "" : (d.delta[i] > 0 ? "slower" : "faster")) + '">' + fmtDelta(d.delta[i], k === 0) + "</td>" +
        "</tr>";
    }).join("");
    el.innerHTML =
      '<table class="readout-table"><thead><tr><th>Pilote</th><th>km/h</th><th>Rap.</th>' +
      "<th>Accél.</th><th>Frein</th><th>DRS</th><th>Écart</th></tr></thead><tbody>" + rows + "</tbody></table>";
  }

  var pending = null;
  function applyCursor(data, i) {
    pending = { data: data, i: i };
    if (applyCursor.scheduled) return;
    applyCursor.scheduled = true;
    window.requestAnimationFrame(function () {
      applyCursor.scheduled = false;
      var p = pending; if (!p) return;
      var d = p.data.distance[p.i];
      renderReadout(p.data, p.i);
      var charts = plotEl("cmp-charts");
      if (charts && charts.layout && window.Plotly) {
        var shapes = charts.layout.shapes || [];
        var k = shapes.findIndex(function (s) { return s.name === "f1cursor"; });
        var upd = {};
        if (k >= 0) {
          // déplace la ligne existante (affecter un objet entier à shapes[k] en insérerait une nouvelle)
          upd["shapes[" + k + "].x0"] = d;
          upd["shapes[" + k + "].x1"] = d;
        } else {
          upd["shapes[" + shapes.length + "]"] = {
            name: "f1cursor", type: "line", xref: "x", yref: "paper", x0: d, x1: d, y0: 0, y1: 1,
            line: { color: "rgba(255,255,255,0.75)", width: 1 }
          };
        }
        window.Plotly.relayout(charts, upd);
      }
      var track = plotEl("cmp-track");
      if (track && track.data && window.Plotly && p.data.marker_index < track.data.length) {
        window.Plotly.restyle(track, { x: [[p.data.x[p.i]]], y: [[p.data.y[p.i]]] }, [p.data.marker_index]);
      }
    });
  }

  function cursor(hChart, hTrack, cChart, cTrack, slider, data) {
    var nu = window.dash_clientside.no_update;
    if (!data || !data.distance || !data.distance.length) return [nu, ""];
    var trig = (window.dash_clientside.callback_context.triggered || []).map(function (t) { return t.prop_id; });
    var t = trig.length ? trig[0] : "";
    var d = null, fromSlider = false;
    function fromPoint(ev, useCustom) {
      if (!ev || !ev.points || !ev.points.length) return null;
      var pt = ev.points[0];
      if (useCustom) return (pt.customdata !== undefined && pt.customdata !== null) ? Number(pt.customdata) : null;
      return Number(pt.x);
    }
    if (t === "cmp-charts.hoverData") d = fromPoint(hChart, false);
    else if (t === "cmp-charts.clickData") d = fromPoint(cChart, false);
    else if (t === "cmp-track.hoverData") d = fromPoint(hTrack, true);
    else if (t === "cmp-track.clickData") d = fromPoint(cTrack, true);
    else if (t === "cmp-slider.value") { d = Number(slider); fromSlider = true; }
    else d = 0;
    if (d === null || isNaN(d)) return [nu, nu];
    var i = nearestIndex(data.distance, d);
    applyCursor(data, i);
    var label = "Au point : " + Math.round(data.distance[i]) + " m";
    return [fromSlider ? nu : Math.round(data.distance[i]), label];
  }

  /* ------------------------------------------------------------------ replay (F10) */
  var R = { data: null, playing: false, t: 0, speed: 1, last: null, bound: false };

  function replayPositions(t) {
    var data = R.data, xs = [], ys = [];
    var i = Math.floor((t - data.t0) / data.dt);
    var f = (t - data.t0) / data.dt - i;
    data.drivers.forEach(function (d) {
      var n = d.x.length;
      var a = Math.max(0, Math.min(n - 1, i)), b = Math.max(0, Math.min(n - 1, i + 1));
      var xa = d.x[a], xb = d.x[b], ya = d.y[a], yb = d.y[b];
      if (xa === null || xb === null) { xs.push(xa === null ? xb : xa); ys.push(ya === null ? yb : ya); return; }
      xs.push(xa + (xb - xa) * f); ys.push(ya + (yb - ya) * f);  // mouvement lissé entre deux mesures
    });
    return { x: xs, y: ys };
  }

  function lapAt(t) {
    var laps = R.data.lap_starts, lap = 0;
    for (var k = 0; k < laps.length; k++) { if (laps[k] <= t) lap = k + 1; else break; }
    return lap;
  }

  function fmtClock(s) {
    s = Math.max(0, Math.round(s));
    var h = Math.floor(s / 3600), m = Math.floor((s % 3600) / 60), sec = s % 60;
    return (h ? h + ":" + String(m).padStart(2, "0") : m) + ":" + String(sec).padStart(2, "0");
  }

  function drawReplay() {
    var el = plotEl("replay-graph");
    if (!el || !R.data || !el.data) return;
    var p = replayPositions(R.t);
    var idx = R.data.cars_trace;
    if (idx >= el.data.length) return;
    window.Plotly.restyle(el, { x: [p.x], y: [p.y] }, [idx]);
    var range = document.querySelector("#replay-time input, input#replay-time");
    if (range && document.activeElement !== range) range.value = String(Math.round(R.t - R.data.t0));
    var lbl = document.getElementById("replay-clock");
    if (lbl) {
      var lap = lapAt(R.t);
      lbl.textContent = (lap ? "Tour " + lap + "/" + R.data.lap_starts.length + " · " : "") + fmtClock(R.t - R.data.t0);
    }
  }

  function loop(ts) {
    if (!R.playing) { R.last = null; return; }
    if (R.last !== null) {
      R.t += (ts - R.last) / 1000 * R.speed;
      if (R.t >= R.data.t1) { R.t = R.data.t1; R.playing = false; updatePlayButton(); }
    }
    R.last = ts;
    drawReplay();
    window.requestAnimationFrame(loop);
  }

  function updatePlayButton() {
    var b = document.getElementById("replay-play");
    if (b) b.textContent = R.playing ? "❚❚ Pause" : "▶ Lecture";
  }

  function bindReplay() {
    if (R.bound) return;
    R.bound = true;
    document.addEventListener("click", function (e) {
      if (!e.target || e.target.id !== "replay-play" || !R.data) return;
      R.playing = !R.playing;
      if (R.playing && R.t >= R.data.t1) R.t = R.data.t0;
      updatePlayButton();
      if (R.playing) window.requestAnimationFrame(loop);
    });
    document.addEventListener("input", function (e) {
      if (!R.data || !e.target) return;
      if (e.target.id === "replay-time" || (e.target.closest && e.target.closest("#replay-time"))) {
        R.t = R.data.t0 + Number(e.target.value);
        drawReplay();
      }
    });
  }

  function replayInit(data, speed) {
    var nu = window.dash_clientside.no_update;
    bindReplay();
    if (speed) R.speed = Number(speed);
    var trig = (window.dash_clientside.callback_context.triggered || []).map(function (t) { return t.prop_id; });
    if (trig.indexOf("replay-data.data") >= 0 || (trig.length === 0 && data)) {
      R.data = data; R.playing = false; updatePlayButton();
      if (data) {
        R.t = data.t0;
        setTimeout(drawReplay, 50);
        return Math.round(data.t1 - data.t0);
      }
    }
    return nu;
  }

  window.dash_clientside = Object.assign({}, window.dash_clientside, {
    f1: { cursor: cursor, replayInit: replayInit }
  });
})();
