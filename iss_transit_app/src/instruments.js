// Instruments prédéfinis. Dimensions de capteur en mm, pixels en µm.
// Les valeurs sont celles annoncées par les fabricants (arrondies).
export const INSTRUMENTS = [
  { group: 'Smart télescopes', items: [
    { id: 'seestar-s50', name: 'ZWO Seestar S50', focalMm: 250, sensorWmm: 5.57, sensorHmm: 3.13, pixelUm: 2.9, smart: true, solarFilter: true },
    { id: 'seestar-s30', name: 'ZWO Seestar S30', focalMm: 150, sensorWmm: 5.57, sensorHmm: 3.13, pixelUm: 2.9, smart: true, solarFilter: true },
    { id: 'seestar-s30pro', name: 'ZWO Seestar S30 Pro', focalMm: 160, sensorWmm: 7.68, sensorHmm: 4.32, pixelUm: 2.0, smart: true, solarFilter: true },
    { id: 'dwarf3', name: 'DWARFLAB Dwarf 3', focalMm: 150, sensorWmm: 7.68, sensorHmm: 4.32, pixelUm: 2.0, smart: true, solarFilter: true },
    { id: 'dwarf2', name: 'DWARFLAB Dwarf II', focalMm: 100, sensorWmm: 5.57, sensorHmm: 3.13, pixelUm: 1.45, smart: true, solarFilter: true },
    { id: 'vespera2', name: 'Vaonis Vespera II', focalMm: 250, sensorWmm: 11.14, sensorHmm: 6.26, pixelUm: 2.9, smart: true, solarFilter: false },
    { id: 'vesperapro', name: 'Vaonis Vespera Pro', focalMm: 250, sensorWmm: 7.07, sensorHmm: 7.07, pixelUm: 2.0, smart: true, solarFilter: false },
    { id: 'evscope2', name: 'Unistellar eVscope 2', focalMm: 450, sensorWmm: 7.42, sensorHmm: 4.18, pixelUm: 2.9, smart: true, solarFilter: false },
    { id: 'odyssey', name: 'Unistellar Odyssey', focalMm: 320, sensorWmm: 5.57, sensorHmm: 3.13, pixelUm: 2.9, smart: true, solarFilter: false },
  ] },
  { group: 'Appareil photo + téléobjectif', items: [
    { id: 'ff-400', name: 'Plein format + 400 mm', focalMm: 400, sensorWmm: 36, sensorHmm: 24, pixelUm: 5.9 },
    { id: 'ff-600', name: 'Plein format + 600 mm', focalMm: 600, sensorWmm: 36, sensorHmm: 24, pixelUm: 5.9 },
    { id: 'ff-800', name: 'Plein format + 800 mm', focalMm: 800, sensorWmm: 36, sensorHmm: 24, pixelUm: 5.9 },
    { id: 'apsc-400', name: 'APS-C + 400 mm', focalMm: 400, sensorWmm: 23.5, sensorHmm: 15.6, pixelUm: 3.9 },
    { id: 'apsc-600', name: 'APS-C + 600 mm', focalMm: 600, sensorWmm: 23.5, sensorHmm: 15.6, pixelUm: 3.9 },
    { id: 'm43-300', name: 'Micro 4/3 + 300 mm', focalMm: 300, sensorWmm: 17.3, sensorHmm: 13, pixelUm: 3.3 },
    { id: 'p1000', name: 'Bridge Nikon P1000 (zoom max)', focalMm: 539, sensorWmm: 6.17, sensorHmm: 4.55, pixelUm: 1.34 },
  ] },
  { group: 'Télescope + caméra', items: [
    { id: 'sct8-apsc', name: 'SC 203 mm f/10 + APS-C', focalMm: 2032, sensorWmm: 23.5, sensorHmm: 15.6, pixelUm: 3.9 },
    { id: 'sct8-r063', name: 'SC 203 mm f/6.3 + APS-C', focalMm: 1280, sensorWmm: 23.5, sensorHmm: 15.6, pixelUm: 3.9 },
    { id: 'mak127-ff', name: 'Maksutov 127 mm + plein format', focalMm: 1500, sensorWmm: 36, sensorHmm: 24, pixelUm: 5.9 },
    { id: 'apo80-ff', name: 'Lunette 80 mm f/6 + plein format', focalMm: 480, sensorWmm: 36, sensorHmm: 24, pixelUm: 5.9 },
    { id: 'apo100-asi', name: 'Lunette 100 mm f/9 + ZWO ASI 678MC', focalMm: 900, sensorWmm: 7.68, sensorHmm: 4.32, pixelUm: 2.0 },
  ] },
  { group: 'Autre', items: [
    { id: 'custom', name: 'Personnalisé…', focalMm: 1000, sensorWmm: 23.5, sensorHmm: 15.6, pixelUm: 3.9, custom: true },
  ] },
];

export function findInstrument(id) {
  for (const g of INSTRUMENTS) for (const i of g.items) if (i.id === id) return i;
  return INSTRUMENTS[0].items[0];
}
