/* Calculs en arrière-plan, pour ne pas figer l'interface. */
importScripts("vendor/satellite.min.js", "vendor/astronomy.browser.min.js", "engine.js");
onmessage = ({ data }) => {
  const { job, searches } = data;
  const results = [], errors = [];
  searches.forEach((opts, i) => {
    try {
      results.push(...TransitEngine.search(opts, (p) => postMessage({ job, progress: (i + p) / searches.length })));
    } catch (e) {
      errors.push(`${opts.tle.name} : ${e.message}`);
    }
  });
  results.sort((a, b) => a.time - b.time);
  postMessage({ job, results, errors });
};
