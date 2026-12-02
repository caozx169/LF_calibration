'use strict';

const byId = id => document.getElementById(id);
const stage = byId('stage');
const movement = byId('movement');
const variant = byId('variant');
const buttons = [...byId('modes').querySelectorAll('[role=tab]')];
const deg = Math.PI / 180;
const clamp = (value, min, max) => Math.min(max, Math.max(min, value));
const fullCircle = 2 * Math.PI;
const scene = new THREE.Scene();
const camera = new THREE.PerspectiveCamera(35, 1, .1, 80);
const color = {
  shell: 0x46554e, trim: 0x8c9c92, black: 0x202822, glass: 0x4a96a5,
  ring: 0x608f7b, mark: 0x9debab, gold: 0xe5ad57, blue: 0x78c9fb,
  strip: 0xd5dfd2, pz: 0x5080ae, stopped: 0xb27955
};
const refs = {
  renishaw: ['Renishaw 弧形光栅手册', 'https://www.renishaw.com/resourcecentre/download/(538c99043681430e85c9e6b574412a35)?userLanguage=en'],
  tilta: ['Tilta Nano II 安装手册', 'https://static.tilta.com/wp-content/uploads/2023/09/22120231/Nucleus-Nano-II-User-Guide-20230912.pdf#page=18'],
  nikon: ['尼康 PZ 官方说明', 'https://www.nikon.com/company/news/2025/0213_imaging_02/'],
  tether: ['NX Tether 变焦控制', 'https://nikonimglib.com/nx_tether/onlinehelp/en/03_liveview_window_15.html'],
  sdk: ['尼康 Remote SDK', 'https://sdk.nikonimaging.com/information/en/']
};
const modes = {
  scale: { title: '弧形光栅读环角', variant: '光栅类型', movement: '转动镜头环', options: ['增量式 · ATOM DX', '绝对式 · RESOLUTE'], refs: [refs.renishaw], camera: [.67, .26, 7.2] },
  drive: { title: 'Tilta 电机带动镜头环', variant: '传动状态', movement: '移动手轮指令', options: ['两圈牢固贴合', '齿圈打滑', '换向齿隙'], refs: [refs.tilta], camera: [.61, .23, 7.4] },
  pz: { title: '尼康原厂 PZ 变焦', variant: '控制入口', movement: '调整变焦指令', options: ['兼容尼康 Z 机身', '大恒 MARS 采集系统'], refs: [refs.nikon, refs.tether, refs.sdk], camera: [.26, .23, 8.5] }
};
const state = {
  mode: 'scale',
  scale: { variant: 0, position: 38, homed: true, powerOnPosition: 38 },
  drive: { variant: 0, position: 35, driven: 35, ring: 35 },
  pz: { variant: 0, position: 42, actual: 42 }
};

function mesh(parent, geometry, paint, options = {}) {
  const item = new THREE.Mesh(geometry, new THREE.MeshStandardMaterial({ color: paint, roughness: .64, ...options }));
  parent.add(item);
  return item;
}

function box(parent, paint, position, size) {
  const item = mesh(parent, new THREE.BoxGeometry(...size), paint);
  item.position.set(...position);
  return item;
}

function cylinder(parent, paint, x, radius, width, { start = 0, arc = fullCircle, open = false, metalness = 0 } = {}) {
  const geometry = new THREE.CylinderGeometry(radius, radius, width, 100, 1, open, start - Math.PI / 2, arc);
  geometry.rotateZ(-Math.PI / 2);
  const item = mesh(parent, geometry, paint, { side: open ? THREE.DoubleSide : THREE.FrontSide, metalness });
  item.position.x = x;
  return item;
}

const radial = (x, radius, angle) => [x, radius * Math.cos(angle), radius * Math.sin(angle)];
function radialBox(parent, paint, x, radius, angle, size) {
  const item = box(parent, paint, radial(x, radius, angle), size);
  item.rotation.x = angle;
  return item;
}

function group(parent) {
  const item = new THREE.Group();
  parent.add(item);
  return item;
}

function tube(parent, paint, points, radius) {
  const path = new THREE.CatmullRomCurve3(points.map(point => new THREE.Vector3(...point)));
  return mesh(parent, new THREE.TubeGeometry(path, 20, radius, 8, false), paint);
}

function barrel(parent) {
  cylinder(parent, color.trim, -1.81, .83, .13, { metalness: .36 });
  cylinder(parent, color.shell, -.18, .84, 3.22);
  cylinder(parent, color.black, -.91, .93, .59);
  cylinder(parent, color.shell, -.52, .94, .08);
  cylinder(parent, color.shell, .10, .97, .10);
  cylinder(parent, color.shell, 1.28, 1.015, .49);
  cylinder(parent, color.trim, 1.59, 1.025, .105);
  cylinder(parent, color.black, 1.66, .963, .105);
  cylinder(parent, color.glass, 1.72, .87, .014, { metalness: .52 });
  for (let index = 0; index < 60; index++) {
    radialBox(parent, color.shell, -.91, .934, fullCircle * index / 60, [.55, .032, .023]);
  }
  const ring = group(parent);
  cylinder(ring, color.ring, .57, 1.015, .79);
  for (let index = 0; index < 78; index++) {
    radialBox(ring, color.ring, .57, 1.022, fullCircle * index / 78, [.75, .036, .021]);
  }
  radialBox(ring, color.mark, .84, 1.049, .54, [.19, .016, .088]);
  radialBox(parent, color.trim, 1.105, .999, .54, [.16, .026, .027]);
  return ring;
}

function label(text, tone, parent, position) {
  return {text, tone, parent, position: new THREE.Vector3(...position)};
}

function arcScale(parent, radius, absolute) {
  const scale = group(parent);
  const start = -1.24, arc = 2.13, width = .19;
  cylinder(scale, color.trim, .57, radius - .008, .30);
  cylinder(scale, color.strip, .57, radius, width, { start, arc, open: true, metalness: .22 });
  const marks = 91;
  for (let index = 0; index < marks; index++) {
    const length = absolute ? [.064, .15, .11, .079][(index * 7 ^ index >> 2) % 4] : .135;
    radialBox(scale, color.black, .57, radius + .002, start + arc * (index + .5) / marks, [length, .005, .008]);
  }
  if (!absolute) radialBox(scale, color.gold, .57, radius + .008, .51, [.20, .009, .027]);
  return scale;
}

function prepareScale() {
  const model = group(scene);
  const ring = barrel(model);
  const scales = [arcScale(ring, 1.072, false), arcScale(ring, 1.242, true)];
  const heads = scales.map((_, index) => {
    const head = group(model);
    const angle = .51;
    const radius = index ? 1.242 : 1.072;
    radialBox(head, color.blue, .57, radius + .22, angle, [.49, .23, .23]);
    const beam = tube(head, color.blue, [radial(.57, radius + .01, angle), radial(.57, radius + .105, angle)], .023);
    beam.material.emissive.setHex(0x277f9f);
    beam.material.emissiveIntensity = .60;
    tube(head, color.trim, [radial(.13, radius + .20, angle), radial(-.26, radius + .26, angle), radial(-.47, .96, angle)], .047);
    box(head, color.trim, radial(-.48, .955, angle), [.17, .14, .20]);
    return head;
  });
  return {
    model, ring, scales, heads,
    labels: [
      label('固定光学读头', 'blue', heads[0], radial(.57, 1.61, .51)),
      label('固定光学读头', 'blue', heads[1], radial(.57, 1.79, .51)),
      label('光栅随环转', 'gold', model, radial(.57, 1.16, .20)),
      label('原厂变焦环', 'green', model, radial(.94, 1.04, 1.09))
    ]
  };
}

function gear(parent, paint, x, pitch, teeth, width) {
  const toothDepth = pitch * 2 / teeth;
  const profile = new THREE.Shape();
  for (let index = 0; index < teeth; index++) {
    const flank = [[-.5, -1.04], [-.30, -1.04], [-.17, .95], [.17, .95], [.30, -1.04]];
    for (const [fraction, height] of flank) {
      const angle = fullCircle * (index + fraction) / teeth;
      const radius = pitch + toothDepth * height;
      const point = [radius * Math.sin(angle), radius * Math.cos(angle)];
      if (index === 0 && fraction === -.5) profile.moveTo(...point);
      else profile.lineTo(...point);
    }
  }
  profile.closePath();
  const geometry = new THREE.ExtrudeGeometry(profile, { depth: width, bevelEnabled: false });
  geometry.translate(0, 0, -width / 2);
  geometry.rotateY(Math.PI / 2);
  const item = mesh(parent, geometry, paint, { metalness: .16 });
  item.position.x = x;
  return item;
}

const gearRatio = 118 / 28;
function prepareDrive() {
  const model = group(scene);
  const ring = barrel(model);
  const belt = group(model);
  const pitch = 1.088;
  const pinionPitch = pitch / gearRatio;
  const axisAngle = 1.64;
  const [, y, z] = radial(0, pitch + pinionPitch, axisAngle);
  gear(belt, color.gold, .46, pitch, 118, .28);
  radialBox(belt, color.gold, .46, pitch + .023, .54, [.22, .032, .065]);
  const pinion = group(model);
  pinion.position.set(0, y, z);
  gear(pinion, color.gold, .46, pinionPitch, 28, .24);
  cylinder(pinion, color.trim, .21, .11, .36, { metalness: .45 });
  radialBox(pinion, color.black, .585, .155, axisAngle, [.03, .06, .065]);
  const motor = group(model);
  motor.position.set(-.25, y - .08, z + .17);
  box(motor, color.black, [0, 0, 0], [.75, .70, .56]);
  box(motor, color.pz, [-.24, 0, .29], [.20, .54, .034]);
  box(motor, color.blue, [-.08, .19, .293], [.055, .055, .035]);
  box(motor, color.shell, [-.10, -.42, -.08], [.32, .35, .30]);
  const rod = cylinder(model, color.trim, -.22, .16, 3.12, { metalness: .46 });
  rod.position.y = y - .61;
  rod.position.z = z + .09;
  box(model, color.shell, [-1.42, y - .78, z + .09], [.23, .39, .43]);
  return {
    model, ring, belt, pinion,
    labels: [
      label('电机固定在 15 mm 杆上', 'blue', motor, [-.19, .42, .15]),
      label('主动小齿轮', 'gold', pinion, [.55, .15, .05]),
      label('套在外面的齿圈', 'gold', model, radial(.46, 1.17, .20)),
      label('尼康原厂变焦环', 'green', model, radial(.94, 1.05, .87))
    ]
  };
}

function preparePz() {
  const model = group(scene);
  box(model, color.shell, [-2.32, 0, 0], [1.06, 2.02, 2.08]);
  box(model, color.black, [-2.37, .15, 1.07], [.82, 1.41, .085]);
  cylinder(model, color.trim, -1.73, .90, .15, { metalness: .35 });
  cylinder(model, color.shell, -.03, .96, 3.13, { start: 1.85, arc: 3.51, open: true });
  cylinder(model, color.trim, 1.55, 1.00, .17, { start: 1.85, arc: 3.51, open: true });
  box(model, color.black, [-.13, -.65, .28], [2.94, .22, .29]);
  const contacts = group(model);
  for (let index = 0; index < 7; index++) {
    radialBox(contacts, color.gold, -1.62, .86, .60 + index * .102, [.118, .075, .055]);
  }
  const cable = tube(model, color.blue, [[-4.0, -.34, .98], [-3.4, -.32, 1.36], [-3.07, -.30, 1.22], [-2.80, -.29, 1.12]], .048);
  box(model, color.blue, [-2.79, -.29, 1.12], [.13, .13, .11]);
  const motor = box(model, color.gold, [-1.06, .68, .35], [.57, .31, .32]);
  box(model, color.trim, [.11, .64, .35], [2.02, .073, .063]);
  [-1.25, 1.27].forEach(x => cylinder(model, color.glass, x, .58, .07, { metalness: .35 }));
  const carriage = group(model);
  cylinder(carriage, color.mark, 0, .66, .121);
  cylinder(carriage, color.glass, .07, .56, .068, { metalness: .35 });
  box(carriage, color.mark, [0, .65, .35], [.23, .16, .17]);
  return {
    model, contacts, cable, motor, carriage,
    labels: [
      label('机身 USB 接口', 'blue', model, [-2.85, -.18, 1.19]),
      label('卡口触点', 'gold', contacts, [-1.64, .52, .68]),
      label('内置电机', 'gold', model, [-1.06, .85, .35]),
      label('变焦镜组', 'green', carriage, [.06, .42, .57])
    ]
  };
}

const models = { scale: prepareScale(), drive: prepareDrive(), pz: preparePz() };
const lighting = new THREE.HemisphereLight(0xf3fffa, 0xa68566, 2.1);
const light = new THREE.DirectionalLight(0xfff5dd, 2.5);
light.position.set(3, 7, 5);
scene.add(lighting, light);
const grid = new THREE.GridHelper(24, 48, 0x48645a, 0x354940);
grid.position.y = -1.35;
grid.material.transparent = true;
grid.material.opacity = .55;
scene.add(grid);

let renderer;
let yaw, pitch, distance;
let target = new THREE.Vector3();
let drag;
let activeLabels = [];

function orient() {
  camera.position.set(
    target.x + distance * Math.sin(yaw) * Math.cos(pitch),
    target.y + distance * Math.sin(pitch),
    target.z + distance * Math.cos(yaw) * Math.cos(pitch)
  );
  camera.lookAt(target);
}

function positionLabels() {
  const width = stage.clientWidth, height = stage.clientHeight;
  const candidates = [];
  for (const { element, parent, position } of activeLabels) {
    const coords = parent.localToWorld(position.clone()).project(camera);
    const visible = parent.visible && Math.abs(coords.x) < 1.1 && Math.abs(coords.y) < 1.1 && coords.z < 1;
    element.hidden = !visible;
    if (!visible) continue;
    const w = element.offsetWidth, h = element.offsetHeight;
    const x = clamp((coords.x / 2 + .5) * width - w / 2, 4, width - w - 4);
    const y = clamp((.5 - coords.y / 2) * height - h - 6, 4, height - h - 34);
    candidates.push({ element, x, y, w, h });
  }
  candidates.sort((a, b) => a.y - b.y);
  const occupied = [];
  for (const { element, x, y: desiredY, w, h } of candidates) {
    let y = desiredY;
    for (const item of occupied) {
      if (x < item.x + item.w + 5 && x + w + 5 > item.x) {
        y = Math.max(y, item.y + item.h + 5);
      }
    }
    if (y + h > height - 31) {
      element.hidden = true;
      continue;
    }
    element.style.transform = `translate(${x}px, ${y}px)`;
    occupied.push({ x, y, w, h });
  }
}

function render() {
  if (!renderer) return;
  orient();
  renderer.render(scene, camera);
  positionLabels();
}

const angle = value => `${value.toFixed(1)}°`;

function updateScale() {
  const { variant: absolute, position, homed, powerOnPosition } = state.scale;
  const { ring, scales, heads } = models.scale;
  ring.rotation.x = position * deg;
  scales.forEach((item, index) => { item.visible = index === absolute; });
  heads.forEach((item, index) => { item.visible = index === absolute; });
  const rows = [['green', '真实环角', angle(position)]];
  if (absolute || homed) rows.push(['blue', '读头输出换算的环角', angle(position)]);
  else rows.push(['blue', '上电后的转角', `Δ ${angle(position - powerOnPosition)}`]);
  const note = absolute
    ? '固定读头识别局部码纹，上电即可读位置。最小弯曲半径 50 mm，变焦环 R43.7 mm 需要加大载体。'
    : homed
      ? '读头固定，等距刻线随环经过读头。经过参考点后，累计位移可换算为环角。'
      : '当前位置的刻线与别处相同。读头能跟踪移动量，转回参考点后才能恢复相对零点的环角。';
  return { rows, note };
}

function updateDrive() {
  const { position, driven, ring, variant } = state.drive;
  const model = models.drive;
  model.pinion.rotation.x = -position * gearRatio * deg;
  model.belt.rotation.x = driven * deg;
  model.ring.rotation.x = ring * deg;
  const rows = [['gold', '小齿轮转角示意', angle(-position * gearRatio)], ['gold', '外套齿圈角度', angle(driven)], ['green', '原厂环实际角度', angle(ring)]];
  const notes = [
    '电机在支撑杆上固定，小齿轮转动，外套齿圈带着原厂环转。安装后按镜头做行程校准。',
    '拖动指令，两个齿轮继续啮合，原厂环停在打滑开始的位置。装在主动轴上的编码器会继续报转角。',
    '先向一边拖动，再往回拖一点。小齿轮先穿过齿隙，两个环停住，另一侧齿面接触后才接着转。'
  ];
  return { rows, note: notes[variant] };
}

function updatePz() {
  const { variant: mars, position, actual } = state.pz;
  const model = models.pz;
  model.carriage.position.x = -.65 + actual / 90 * 1.40;
  model.motor.material.color.setHex(mars ? color.stopped : color.gold);
  model.cable.material.color.setHex(mars ? color.stopped : color.blue);
  model.contacts.children.forEach(pin => pin.material.color.setHex(mars ? color.stopped : color.gold));
  const signal = mars ? ['大恒采集控制', '→', '缺少尼康 Z 卡口供电与通信'] : ['NX Tether', '→', 'USB / 尼康 Z 机身', '→', '卡口触点', '→', 'PZ 电机'];
  const note = mars
    ? '接入独立的 Z 镜头控制器需要解决机械安装、供电和卡口通信。现有 AF-S 70–200E 的变焦由外部转环驱动。'
    : '电脑对兼容机身发指令。机身通过卡口向镜头供电并通信，镜头内部驱动镜组。剖面为通用原理示意。';
  return {
    rows: [['blue', '变焦指令', `${Math.round(position / .9)}%`], ['green', '镜组行程示意', `${Math.round(actual / .9)}%`]],
    note, signal, blocked: Boolean(mars)
  };
}

const updates = { scale: updateScale, drive: updateDrive, pz: updatePz };

function refresh() {
  const { rows, note, signal, blocked } = updates[state.mode]();
  byId('reading').replaceChildren(...rows.flatMap(([tone, title, value]) => {
    const dt = document.createElement('dt');
    const dd = document.createElement('dd');
    const spot = document.createElement('span');
    spot.className = `swatch ${tone}`;
    dt.append(spot, title);
    dd.textContent = value;
    return [dt, dd];
  }));
  byId('note').textContent = note;
  const path = byId('signal');
  path.hidden = !signal;
  path.classList.toggle('blocked', Boolean(blocked));
  path.replaceChildren(...(signal || []).map(text => {
    const part = document.createElement('span');
    part.textContent = text;
    return part;
  }));
  const { mode } = state;
  const { position, variant: selected } = state[mode];
  movement.value = position;
  movement.setAttribute('aria-valuetext', mode === 'pz' ? `${Math.round(position / .9)}%` : angle(position));
  byId('home').hidden = selected === 1;
  render();
}

function selectMode(mode) {
  state.mode = mode;
  const settings = modes[mode];
  for (const [name, model] of Object.entries(models)) model.model.visible = name === mode;
  for (const button of buttons) {
    const selected = button.dataset.mode === mode;
    button.setAttribute('aria-selected', selected);
    button.tabIndex = selected ? 0 : -1;
  }
  byId('controls').setAttribute('aria-labelledby', `tab-${mode}`);
  byId('heading').textContent = settings.title;
  byId('variant-label').textContent = settings.variant;
  byId('movement-label').textContent = settings.movement;
  variant.replaceChildren(...settings.options.map((name, index) => new Option(name, index)));
  variant.value = state[mode].variant;
  byId('scale-actions').hidden = mode !== 'scale';
  byId('sources').replaceChildren(...settings.refs.map(([title, url]) => {
    const anchor = document.createElement('a');
    anchor.href = url;
    anchor.textContent = title;
    anchor.target = '_blank';
    anchor.rel = 'noopener noreferrer';
    return anchor;
  }));
  activeLabels = models[mode].labels.map(info => {
    const element = document.createElement('span');
    element.className = `pin ${info.tone}`;
    element.textContent = info.text;
    return { ...info, element };
  });
  byId('pins').replaceChildren(...activeLabels.map(({ element }) => element));
  [yaw, pitch, distance] = settings.camera;
  target = new THREE.Vector3(mode === 'pz' ? -.85 : 0, -.02, mode === 'drive' ? .36 : 0);
  resize();
  refresh();
}

function moveTo(position) {
  const { mode } = state;
  const view = state[mode];
  view.position = position;
  if (mode === 'scale' && position === 0) view.homed = true;
  if (mode === 'drive') {
    view.driven = view.variant === 2 ? clamp(view.driven, position - 4, position + 4) : position;
    if (view.variant !== 1) view.ring = view.driven;
  }
  if (mode === 'pz' && view.variant === 0) view.actual = position;
  refresh();
}

variant.addEventListener('change', () => {
  const view = state[state.mode];
  view.variant = Number(variant.value);
  moveTo(view.position);
});
movement.addEventListener('input', () => moveTo(Number(movement.value)));
byId('home').addEventListener('click', () => moveTo(0));
byId('restart').addEventListener('click', () => {
  state.scale.homed = false;
  state.scale.powerOnPosition = state.scale.position;
  refresh();
});
buttons.forEach(button => button.addEventListener('click', () => selectMode(button.dataset.mode)));
byId('modes').addEventListener('keydown', event => {
  const direction = { ArrowRight: 1, ArrowLeft: -1 }[event.key];
  if (!direction) return;
  event.preventDefault();
  const index = buttons.indexOf(event.target);
  const button = buttons[(index + direction + buttons.length) % buttons.length];
  selectMode(button.dataset.mode);
  button.focus();
});

function resize() {
  if (!renderer) return;
  const { clientWidth: width, clientHeight: height } = stage;
  camera.aspect = width / height;
  camera.fov = camera.aspect < 1.31 ? Math.min(52, 35 * 1.31 / camera.aspect) : 35;
  camera.updateProjectionMatrix();
  renderer.setSize(width, height, false);
  render();
}

function attachOrbit(canvas) {
  canvas.addEventListener('pointerdown', event => {
    drag = { x: event.clientX, y: event.clientY };
    canvas.setPointerCapture(event.pointerId);
  });
  canvas.addEventListener('pointermove', event => {
    if (!drag) return;
    yaw -= (event.clientX - drag.x) * .010;
    pitch = clamp(pitch + (event.clientY - drag.y) * .010, -1.22, 1.27);
    drag = { x: event.clientX, y: event.clientY };
    render();
  });
  canvas.addEventListener('lostpointercapture', () => { drag = undefined; });
  canvas.addEventListener('wheel', event => {
    event.preventDefault();
    distance = clamp(distance * Math.exp(event.deltaY * .001), 4.6, 18);
    render();
  }, { passive: false });
}

try {
  renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true });
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, 2));
  renderer.domElement.setAttribute('aria-label', '可旋转的镜头变焦原理三维图');
  stage.prepend(renderer.domElement);
  attachOrbit(renderer.domElement);
  new ResizeObserver(resize).observe(stage);
} catch (error) {
  console.error(error);
  byId('failure').hidden = false;
}
selectMode('scale');
document.documentElement.dataset.ready = renderer ? 'true' : 'error';
