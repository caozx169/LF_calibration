const V = (x = 0, y = 0, z = 0) => new THREE.Vector3(x, y, z);
const C = {
  steel:0xaab9c5, darkSteel:0x516374, board:0xa8bcca, motor:0xad414d, print:0xcf862c,
  stand:0xaf6928, bridge:0x448897, gear:0xc69b49, ring:0x28a18c, magnet:0x5d8cc8,
  pcb:0x27715e, lens:0x31393f, camera:0x2e597a, shim:0xe1c169
};
const printedMeshes = new Map();
const colors = new Map();
const INFO = {
  board: ['光学面包板', '25 mm / M6 网格。C1、C3、C4 分别从上方锁入，螺钉头下放大垫圈。', 'board'],
  camera: ['MARS-6500 相机', '前端连镜头，壳体后部由 C4b 轻托。后部散热和接线区域留空。', 'camera'],
  lens: ['Nikon 镜头与原厂脚座', '镜头脚通过两颗 1/4″-20 螺钉从下方锁到 C3。原厂脚座在镜头后段。', 'lens'],
  riser: ['C3 镜头脚转接座', '22.5 mm 高。上接原厂脚座，下锁面包板。光轴距板面标称 100 mm。', 'print'],
  cradle: ['C4 / C4b 相机后托', '两颗 M6 调高螺钉顶住 C4b 底部凹坑。2 mm EVA 垫轻贴相机壳体。', 'print'],
  focusRing: ['对焦 Tilta 齿圈 · −X 驱动', '套于 Ø86.5 mm 对焦环，中心 Z=93.5 mm。两只闭合齿圈均从镜口套入。', 'ring'],
  zoomRing: ['变焦 Tilta 齿圈 · +X 驱动', '套于 Ø87.4 mm 变焦环，中心 Z=153.5 mm。实装确认 85–87 mm 的齿圈能越过 Ø88.5 mm 镜口并箍紧。', 'ring'],
  focusDrive: ['对焦驱动 · −X', 'EAFN 通过联轴器带动齿轮轴。轴线与光轴平行。点「对焦轴系」展开每个零件。', 'motor'],
  zoomDrive: ['变焦驱动 · +X', 'EAFN 通过联轴器带动齿轮轴。轴线与光轴平行。点「变焦轴系」展开每个零件。', 'motor'],
  stand: ['C1 面包板支架', '底槽锁 M6。C2 沿横向滑槽调齿隙，名义中心距 67.2 mm，调节范围 62–74 mm。预紧四颗 M5，调好侧向防退顶丝，再锁紧四颗 M5。', 'stand'],
  seat: ['C2 电机与双轴承座', '背面两颗 M4 装 EAFN。两端各一颗 626ZZ，孔阶定位轴承外圈。正面两颗 M3 接 C5。', 'print'],
  motor: ['EAFN 电机 · Ø4 出轴', '电机壳固定在 C2 后端。Ø4 输出轴插进 4→6 mm 联轴器，拧紧原配紧定件。', 'motor'],
  coupler: ['4→6 mm 联轴器', '后端夹 EAFN 出轴，前端夹 Ø6 光轴。外形和插入位置按 V7 名义堆叠示意。', 'darkSteel'],
  stop: ['Ø6 限位环 · 带顶丝', '置于联轴器与后轴承之间，锁在光轴上。Ø12 × 5 mm，外径上限 Ø15 mm。', 'darkSteel'],
  rearShim: ['后调整垫片 · Ø6 × Ø9 × 1', '放在限位环与后轴承之间，仅抵住轴承内圈，避开防尘盖。', 'shim'],
  rearBearing: ['后 626ZZ · Ø6 × Ø19 × 6', '从 C2 后端插入后轴承座孔，外圈抵住孔阶。', 'steel'],
  frontBearing: ['前 626ZZ · Ø6 × Ø19 × 6', '从 C2 前端插入前轴承座孔，与后轴承共同承受齿轮啮合力。', 'steel'],
  frontShim: ['前调整垫片 · Ø6 × Ø9', '示意放在前轴承和轮毂之间，仅接触轴承内圈。按试装测量确定叠厚和轴向间隙。', 'shim'],
  shaft: ['304 精密光轴 · Ø6 × 60', '穿过两个轴承和 50T 齿轮。后端接联轴器，前端伸出齿轮端面约 1.5 mm，用于贴磁铁。', 'steel'],
  pinion: ['m0.8 / 50T 主动齿轮', 'Ø6 内孔顶丝锁轴，轮毂朝电机一侧。齿面与 Tilta 齿圈对齐，图中齿宽 5 mm。', 'gear'],
  magnet: ['径向充磁磁铁 · Ø6 × 2.5', '平贴光轴端面并对中，随轴旋转。图中双色表示直径两侧的 N/S 极。', 'magnet'],
  bridge: ['C5 编码器桥盖', '安装在 C2 的前端，单侧支腿绕过齿轮。Ø9 对中窗对应轴端磁铁。', 'bridge'],
  pcb: ['AS5048A 编码器', '板固定在 C5，芯片与磁铁同轴，设计气隙 1.2 mm。PCB、芯片和气隙以实物为准。', 'pcb']
};
const OVERALL = [
  ['camera','相机'],['lens','镜头与原厂脚'],['riser','C3 脚座转接'],['cradle','C4 / C4b 后托'],
  ['focusRing','对焦齿圈'],['zoomRing','变焦齿圈'],['focusDrive','对焦驱动'],['zoomDrive','变焦驱动'],
  ['board','25 mm / M6 面包板']
];
const AXIAL = [
  ['motor','EAFN 电机'],['coupler','4→6 联轴器'],['stop','限位环＋顶丝'],['rearShim','后内圈垫片'],
  ['rearBearing','后 626ZZ'],['frontBearing','前 626ZZ'],['frontShim','前调整垫片'],['pinion','50T 齿轮＋顶丝'],
  ['magnet','径向磁铁'],['pcb','AS5048A'],['shaft','Ø6 × 60 光轴'],['seat','C2 轴承座'],['bridge','C5 桥盖'],['stand','C1 支架']
];

function material(color) {
  if (!colors.has(color)) colors.set(color, new THREE.MeshStandardMaterial({
    color, roughness:0.64, metalness:0.09
  }));
  return colors.get(color);
}

function solid(geometry, color, x = 0, y = 0, z = 0) {
  const mesh = new THREE.Mesh(geometry, material(color));
  mesh.position.set(x,y,z);
  return mesh;
}
function box(w,h,d,x,y,z,color) {
  return solid(new THREE.BoxGeometry(w,h,d),color,x,y,z);
}
function cylinder(radius,length,x,y,z,color,segments=58) {
  const mesh = solid(new THREE.CylinderGeometry(radius,radius,length,segments),color,x,y,z);
  mesh.rotation.x = Math.PI/2;
  return mesh;
}
function ring(outer, inner, depth, color, teeth=0, pitch=outer) {
  const profile = new THREE.Shape();
  const points = teeth ? teeth*4 : 80;
  for (let i=0; i<points; i++) {
    const angle = i * Math.PI * 2 / points;
    const tip = !teeth || i % 4 === 1 || i % 4 === 2;
    const radius = tip ? outer : pitch - 0.85;
    const x = radius*Math.cos(angle), y = radius*Math.sin(angle);
    if (i === 0) profile.moveTo(x,y); else profile.lineTo(x,y);
  }
  profile.closePath();
  if (inner) {
    const hole = new THREE.Path();
    hole.absarc(0,0,inner,0,Math.PI*2,true);
    profile.holes.push(hole);
  }
  const geometry = new THREE.ExtrudeGeometry(profile, {depth,curveSegments:26,bevelEnabled:false});
  geometry.translate(0,0,-depth/2);
  return solid(geometry,color);
}

function stackRing(group, outer, inner, depth, color, z) {
  const item = ring(outer,inner,depth,color);
  item.position.z = z;
  group.add(item);
}

function screw(d, length, color, x,y,z, rotation=0, screwHead=true) {
  const handle = new THREE.Group();
  handle.position.set(x,y,z);
  handle.rotation.x = rotation;
  handle.add(cylinder(d/2,length,0,0,-length/2,color,18));
  if (screwHead) {
    handle.add(cylinder(d*0.79,d*0.76,0,0,d*.38,color,24));
    handle.add(cylinder(d*.39,.12,0,0,d*.76+.1,0x314654,6));
  } else {
    handle.add(cylinder(d*.29,.1,0,0,.07,0x2a3542,6));
  }
  return handle;
}

function boardFastener(target,x,y,z) {
  const washer = ring(8,3.3,1.5,C.steel);
  washer.rotation.x = -Math.PI/2;
  washer.position.set(x,y+.75,z);
  target.add(washer,screw(6,20,C.steel,x,y+1.5,z,-Math.PI/2));
}

async function loadPrinted() {
  await Promise.all(PRINTED.map(async ({id,matrix,compressed}) => {
    const bytes = Uint8Array.from(atob(compressed), c=>c.charCodeAt(0));
    const raw = await new Response(new Blob([bytes]).stream().pipeThrough(new DecompressionStream('gzip'))).arrayBuffer();
    const data = new DataView(raw);
    const count = data.getUint32(80,true);
    const pos = new Float32Array(count * 9);
    for (let face=0; face<count; face++) {
      const start=84+face*50+12;
      for (let i=0;i<9;i++) pos[face*9+i]=data.getFloat32(start+4*i,true);
    }
    const geometry = new THREE.BufferGeometry();
    geometry.setAttribute('position',new THREE.BufferAttribute(pos,3));
    geometry.computeVertexNormals();
    geometry.applyMatrix4(new THREE.Matrix4().set(...matrix));
    geometry.computeBoundingBox();
    printedMeshes.set(id, geometry);
  }));
}

function part(scene, objects, id, group, center, offset, axialOffset, side='') {
  const object = new THREE.Group();
  object.position.copy(center);
  object.userData = {id,group,center,offset,axialOffset,side};
  scene.add(object);
  objects.push(object);
  return object;
}

function makeWorld(scene) {
  const objects=[];
  const add=(id,group,center,offset=V(),axis=V(),side='')=>part(scene,objects,id,group,center,offset,axis,side);
  const custom=(target,id,color)=>{
    const shape=solid(printedMeshes.get(id),color);
    shape.position.copy(target.position).negate();
    target.add(shape);
  };
  const board=add('board','board',V(0,-100,30),V(0,-34,0));
  board.add(box(300,12,360,0,-6,0,C.board));
  for (let x=-125;x<=125;x+=25) for (let z=-175;z<=175;z+=25) {
    const rim=ring(3.45,2.6,.16,0x899fac);
    rim.rotation.x=-Math.PI/2;
    rim.position.set(x,.05,z);
    board.add(rim, cylinder(2.6,.12,x,.065,z,0x4d6472,16));
    board.children.at(-1).rotation.x=0;
  }

  const camera=add('camera','camera',V(0,0,-72),V(0,52,-54));
  camera.add(box(85,85,26,0,0,28.9,0x3d464e),box(85.2,85.2,26,0,0,2.9,C.camera),
    box(85,85,30.5,0,0,-25.35,0x37434e),box(77,77,19.6,0,0,-51,0x3b434c),
    cylinder(30.5,30.1,0,0,56.95,0x444e56));
  for (let x=-34;x<=34;x+=8.5) camera.add(box(2.4,73,11,x,0,-63,0x697b86));
  camera.add(box(24,17,4,21,0,-70,0x25323b));

  const lens=add('lens','lens',V(),V(0,81,0));
  const segments=[
    [0,11,30.5,0x65747e],[11,22,37.5,0x3c464c],[22,38,41.6,0x46505a],[38,79.5,40.2,0x364048],
    [79.5,107.5,43.25,0x252e35],[107.5,136.5,41.2,0x3e484f],[136.5,170.5,43.7,0x252e35],
    [170.5,187,43.7,0x414a51],[187,202.5,44.25,0x505c63]
  ];
  for(const [start,end,r,color] of segments) {
    if(end === 202.5) stackRing(lens,r,38.3,end-start,color,(start+end)/2);
    else lens.add(cylinder(r,end-start,0,0,(start+end)/2,color,92));
  }
  for (const [z,r,d] of [[93.5,43.25,27.4],[153.5,43.7,33.4]]) {
    for (let i=0;i<96;i++) {
      const angle=i/96*Math.PI*2;
      const rib=box(.92,.76,d,Math.cos(angle)*r,Math.sin(angle)*r,z,0x434d53);
      rib.rotation.z=angle+Math.PI/2;
      lens.add(rib);
    }
  }
  lens.add(cylinder(37.8,1.1,0,0,192.2,0x1d333e),cylinder(27,.36,0,0,192.92,0x294954));
  lens.add(box(8,18,32,-38,4,55,0x202a30),box(11,7.6,15,1,39,59,0x263c46));
  lens.add(box(30,34,22,0,-56,30,0x414d56),box(25,8,52,0,-73.5,30,0x546472));

  const riser=add('riser','riser',V(0,-88.75,30),V(0,33,0));
  custom(riser,'C3',C.print);
  for(const x of [-25,25]) for(const z of [-25,25]) boardFastener(riser,x,4.25,z);
  for(const z of [-15,15]) {
    const fastener=screw(6.35,19,C.steel,0,-3.25,z,Math.PI/2);
    const washer=ring(8,3.25,1.5,C.steel);
    washer.rotation.x=Math.PI/2; washer.position.set(0,-2.5,z);
    riser.add(fastener,washer);
  }

  const cradle=add('cradle','cradle',V(0,-78,-65),V(0,8,0));
  custom(cradle,'C4',C.print);
  for(const x of [-50,50]) boardFastener(cradle,x,-15,-5);
  const pad=add('pad','cradle',V(0,-46,-65),V(0,30,0));
  custom(pad,'C4b',C.print);
  pad.add(box(79,2,33,0,2.5,0,0x53636a));
  for(const x of [-25,25]) cradle.add(screw(6,30,C.steel,x,24,0,-Math.PI/2));

  for(const [side,sign,gz,letter] of [['focus',-1,93.5,'L'],['zoom',1,153.5,'R']]) {
    const group=side+'Drive';
    const ringID=side+'Ring';
    const tilta=add(ringID,ringID,V(0,0,gz),V(0,81,side==='focus'?131:115));
    tilta.add(ring(side==='focus'?47.6:47.8,side==='focus'?43.26:43.71,8,C.ring,118,47.2));
    const sx=sign*67.2;
    const at=(id,z,wholeZ=0,axisZ=0,axisY=0,wholeY=24)=>
      add(id,group,V(sx,0,gz+z),V(sign*92,wholeY,wholeZ),V(0,axisY,axisZ),side);

    const stand=add('stand',group,V(sign*84,-63,gz-86),V(sign*39,0,-14),V(0,-28,-15),side);
    custom(stand,'C1'+letter,C.stand);
    const boardZ = side==='focus' ? -20 : 55;
    for(const x of [50,100]) boardFastener(stand,sign*(x-84),-25,boardZ-stand.position.z);
    const stopScrew=screw(5,25,C.darkSteel,sign*38,-39+63,14,0,false);
    stopScrew.rotation.y=sign*Math.PI/2; stand.add(stopScrew);

    const seat=at('seat',-43,0,54,-48);
    custom(seat,'C2'+letter,C.print);
    for(const x of [-10,28]) for(const y of [-28,-50]) {
      seat.add(screw(5,30,C.steel,sign*x,y,-22.7));
    }
    seat.add(screw(5,20,C.darkSteel,sign*28,-39,-25,false));
    for(const y of [-9,9]) seat.add(screw(4,10,C.steel,sign*33.5,y,-25));

    const motor=at('motor',-72,-52,-116);
    motor.add(box(52,41,59.5,sign*11.5,0,-29.75,C.motor),
      box(51.4,40.4,2.4,sign*11.5,0,-.95,0x777d83),
      box(51.5,40.5,2,sign*11.5,0,-59.4,0x53444a),
      box(7.8,3,1,sign*21,5,-60.6,0x192731));
    motor.add(cylinder(4.1,1.6,0,0,.8,C.steel),cylinder(2,10.8,0,0,5.4,C.steel,30));
    const coupler=at('coupler',-58,-23,-93);
    stackRing(coupler,9.2,3.0,13.7,C.darkSteel,7.0);
    stackRing(coupler,9.2,2.05,11.7,C.darkSteel,-7.7);
    stackRing(coupler,8.85,3.0,2.6,C.steel,-.85);
    for(const z of [-9,8.6]) coupler.add(screw(3,6,C.steel,0,9.15,z,-Math.PI/2,false));

    const stop=at('stop',-41.5,0,-68);
    stackRing(stop,6,3,5,C.darkSteel,0);
    stop.add(screw(3,3.1,C.steel,0,6,0,-Math.PI/2,false));

    const washer=(id,z,axisZ)=>{
      const target=at(id,z,0,axisZ);
      stackRing(target,4.5,3,1,C.shim,0);
    };
    washer('rearShim',-38.5,-55);
    washer('frontShim',-13.5,12);

    function bearing(id,z,axisZ) {
      const target=at(id,z,0,axisZ);
      stackRing(target,9.5,7.75,6,C.steel,0);
      stackRing(target,7.75,4.5,5.22,0x7794a9,0);
      stackRing(target,4.5,3,6,0xd6dfe5,0);
    }
    bearing('rearBearing',-35,-40);
    bearing('frontBearing',-17,-4);

    const shaft=at('shaft',-26,0,14,47);
    shaft.add(cylinder(3,60,0,0,0,0xb3c4cf,28));
    const pinion=at('pinion',0,15,25);
    const gear=ring(20.8,3,5,C.gear,50,20);
    gear.rotation.z=.022;
    pinion.add(gear);
    stackRing(pinion,15,3,9,0xb68b43,-7);
    pinion.add(screw(4,8,0x3f3d36,0,15,-7,-Math.PI/2,false));

    const magnet=at('magnet',5.25,17,58);
    for(const [index,hue] of [C.magnet,0xd57472].entries()) {
      const half=solid(new THREE.CylinderGeometry(3,3,2.5,32,1,false,index*Math.PI,Math.PI),hue);
      half.rotation.x=Math.PI/2;
      magnet.add(half);
    }
    const bridge=at('bridge',8,44,95,-45);
    custom(bridge,'C5'+letter,C.bridge);
    for(const y of [-13,13]) bridge.add(screw(3,16,C.steel,sign*23,y,2.5));

    const pcb=at('pcb',11.3,64,109);
    pcb.add(box(24,24,1.6,0,0,0,C.pcb),box(5.8,5.3,2.8,0,0,-2.2,0x1b252d));
    for(let i=0;i<6;i++) pcb.add(box(.72,2.3,4.5,-6.35+i*2.54,8,2.8,0xc9a666));
    for(const x of [-8,8]) for(const y of [-8,8]) pcb.add(cylinder(1.5,.7,x,y,1,C.steel,12));
  }
  return objects;
}

function line(points,color,dashed=false) {
  const geometry = new THREE.BufferGeometry().setFromPoints(points);
  const material = dashed ? new THREE.LineDashedMaterial({color,dashSize:4,gapSize:3}) : new THREE.LineBasicMaterial({color});
  const segment=new THREE.Line(geometry,material);
  segment.computeLineDistances();
  return segment;
}

function makeViewer(el, scope='all', spread=0, numbered=false, sheet=false) {
  const scene = new THREE.Scene();
  scene.background=new THREE.Color(0xedf3f6);
  scene.add(new THREE.HemisphereLight(0xf7fbff,0x8299a8,2.15));
  const key=new THREE.DirectionalLight(0xfff7e8,2.1);
  key.position.set(170,280,220); scene.add(key);
  const fill=new THREE.DirectionalLight(0xc7ddf4,.95);
  fill.position.set(-210,95,-180); scene.add(fill);
  const camera = new THREE.OrthographicCamera(-1,1,1,-1,.1,3000);
  const renderer = new THREE.WebGLRenderer({antialias:true, preserveDrawingBuffer:sheet});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio, sheet?2:1.75));
  renderer.outputColorSpace=THREE.SRGBColorSpace;
  renderer.toneMapping=THREE.ACESFilmicToneMapping;
  renderer.toneMappingExposure=1.02;
  renderer.domElement.setAttribute('aria-label','双 EAFN 安装关系三维模型');
  el.prepend(renderer.domElement);

  const objects=makeWorld(scene);
  const guide=line([V(),V()],0x7893a4,true);
  const projection=new THREE.Vector3();
  scene.add(guide);
  const labels=el.querySelector('.labels');
  const direction=V();
  let selected='', ghost=false, view='iso', distanceScale=1, width=0, height=0;
  const baseMaterials = new Map();
  const displayMaterials = new Map();
  for(const item of objects) item.traverse(node=>{ if(node.isMesh) baseMaterials.set(node,node.material); });

  function preset(which) {
    view=which;
    const vector = which==='top' ? V(0,1,.0001) : which==='side' ? (sheet?V(-1,.13,.31):V(-1,.11,0))
      : scope==='all' ? V(sheet?1.16:1.25,sheet?.87:.96,sheet?.85:1.06) : V(-1,.4,.28);
    direction.copy(vector).normalize();
    distanceScale=1;
  }
  preset('iso');

  function update() {
    for(const item of objects) {
      const data=item.userData;
      item.visible=scope==='all'||data.side===scope;
      item.position.copy(data.center).addScaledVector(scope==='all'?data.offset:data.axialOffset,spread);
      item.traverse(mesh=>{
        if(!mesh.isMesh) return;
        const base=baseMaterials.get(mesh);
        const faded=ghost && (data.id==='seat'||data.id==='bridge');
        const match=selected && selected===(scope==='all'?data.group:data.id);
        if (!faded && !match) { mesh.material=base; return; }
        const cacheKey=base.id+'|'+Boolean(faded)+'|'+Boolean(match);
        if(!displayMaterials.has(cacheKey)) {
          const variant=base.clone();
          variant.transparent=faded;
          variant.opacity=faded?.22:1;
          variant.depthWrite=!faded;
          variant.emissive.setHex(match?0x337faa:0);
          variant.emissiveIntensity=match?.36:0;
          displayMaterials.set(cacheKey,variant);
        }
        mesh.material=displayMaterials.get(cacheKey);
      });
    }

    guide.visible=scope!=='all'&&spread>.05;
    if(guide.visible) {
      const motor=objects.find(o=>o.visible&&o.userData.id==='motor');
      const pcb=objects.find(o=>o.visible&&o.userData.id==='pcb');
      const xyz=guide.geometry.getAttribute('position');
      xyz.setXYZ(0,motor.position.x,0,motor.position.z);
      xyz.setXYZ(1,pcb.position.x,0,pcb.position.z+14);
      xyz.needsUpdate=true;
      guide.geometry.computeBoundingSphere();
      guide.computeLineDistances();
    }
    draw();
  }

  function draw() {
    const newWidth=el.clientWidth, newHeight=el.clientHeight;
    if (!newWidth||!newHeight) return;
    if(newWidth!==width||newHeight!==height) {
      width=newWidth; height=newHeight;
      renderer.setSize(width,height,false);
    }
    const bounds=new THREE.Box3();
    scene.updateMatrixWorld(true);
    for(const item of objects) if(item.visible) bounds.union(new THREE.Box3().setFromObject(item));
    const center=bounds.getCenter(V());
    camera.position.copy(center).addScaledVector(direction,950);
    camera.lookAt(center); camera.updateMatrixWorld();
    const cameraBounds=new THREE.Box3();
    for(const item of objects) {
      if(!item.visible) continue;
      const b=new THREE.Box3().setFromObject(item);
      for(const x of [b.min.x,b.max.x]) for(const y of [b.min.y,b.max.y]) for(const z of [b.min.z,b.max.z]) {
        cameraBounds.expandByPoint(projection.set(x,y,z).applyMatrix4(camera.matrixWorldInverse));
      }
    }
    const extent=cameraBounds.getSize(V()), mid=cameraBounds.getCenter(V());
    const aspect=width/height;
    const half=Math.max(extent.y/2,extent.x/(2*aspect)) * (sheet?1.12:1.16) / distanceScale;
    camera.left=mid.x-half*aspect; camera.right=mid.x+half*aspect;
    camera.bottom=mid.y-half; camera.top=mid.y+half;
    camera.updateProjectionMatrix();
    renderer.render(scene,camera);
    el.dataset.triangles=renderer.info.render.triangles;
    if(numbered) drawPins();
  }

  function drawPins() {
    labels.replaceChildren();
    const list=scope==='all'?OVERALL:AXIAL;
    list.forEach(([id],index)=>{
      const item=objects.find(o=>o.visible&&(scope==='all'?
        (id.endsWith('Drive') ? o.userData.group===id&&o.userData.id==='motor' : o.userData.group===id)
        :o.userData.id===id));
      if(!item) return;
      new THREE.Box3().setFromObject(item).getCenter(projection);
      if(scope==='all'&&id==='board') projection.set(-110,item.position.y+1,152);
      if(scope==='all'&&id==='lens') projection.set(0,38+item.position.y,60);
      if(scope==='all'&&id==='cradle') projection.set(6,item.position.y+6,item.position.z);
      if(scope!=='all'&&id==='shaft') projection.z+=23;
      projection.project(camera);
      const pin=document.createElement('span');
      const above=scope!=='all'&&index<10;
      pin.className=above?'pin above':'pin';
      pin.textContent=index+1;
      pin.style.left=(50+projection.x*50)+'%';
      pin.style.top=above?'calc('+(50-projection.y*50)+'% - 28px)':(50-projection.y*50)+'%';
      labels.append(pin);
    });
  }

  const surface=renderer.domElement;
  let lastPointer=null, dragged=false;
  if(!sheet) {
    surface.addEventListener('pointerdown',e=>{
      lastPointer={x:e.clientX,y:e.clientY}; dragged=false; surface.setPointerCapture(e.pointerId);
    });
    surface.addEventListener('pointermove',e=>{
      if(!lastPointer) return;
      const dx=e.clientX-lastPointer.x,dy=e.clientY-lastPointer.y;
      if(Math.abs(dx)+Math.abs(dy)<1) return;
      dragged=true;
      lastPointer={x:e.clientX,y:e.clientY};
      const angles=new THREE.Spherical().setFromVector3(direction);
      angles.theta-=dx*.008;
      angles.phi=Math.max(.015, Math.min(Math.PI-.015, angles.phi-dy*.008));
      direction.setFromSpherical(angles);
      draw();
    });
    surface.addEventListener('pointercancel',()=>{lastPointer=null;});
    surface.addEventListener('pointerup',e=>{
      if(!dragged && lastPointer) {
        const bounds=surface.getBoundingClientRect();
        const ray=new THREE.Raycaster();
        ray.setFromCamera(new THREE.Vector2((e.clientX-bounds.left)*2/width-1,1-(e.clientY-bounds.top)*2/height),camera);
        const roots=objects.filter(o=>o.visible&&(!ghost||!['seat','bridge'].includes(o.userData.id)));
        const hit=ray.intersectObjects(roots,true)[0];
        if(hit) {
          let picked=hit.object;
          while(picked.parent!==scene) picked=picked.parent;
          selectPart(scope==='all'?picked.userData.group:picked.userData.id);
        }
      }
      lastPointer=null;
    });
    surface.addEventListener('wheel',e=>{
      e.preventDefault();
      distanceScale=Math.min(5,Math.max(.58,distanceScale*Math.exp(-e.deltaY*.0015)));
      draw();
    },{passive:false});
  }
  new ResizeObserver(draw).observe(el);
  update();
  return {
    scope(next) { scope=next; selected=''; preset('iso'); update(); },
    spread(next) { spread=next; update(); },
    ghost(next) { ghost=next; update(); },
    select(next) { selected=next; update(); },
    view(next) { preset(next); update(); }
  };
}

const $ = (id)=>document.getElementById(id);
let interactive;
let scope='all';
function selectPart(id) {
  const [name,description]=INFO[id];
  $('part-detail').replaceChildren(Object.assign(document.createElement('strong'),{textContent:name}),document.createTextNode(description));
  for(const button of $('parts').querySelectorAll('button')) button.setAttribute('aria-pressed',button.dataset.id===id);
  interactive.select(id);
}
function buildList() {
  const list = scope==='all'?OVERALL:AXIAL;
  $('parts').replaceChildren(...list.map(([id,label])=>{
    const item=document.createElement('li'), button=document.createElement('button'), dot=document.createElement('span');
    dot.className='swatch'; dot.style.setProperty('--swatch','#'+C[INFO[id][2]].toString(16).padStart(6,'0'));
    button.type='button'; button.dataset.id=id;
    button.append(dot,document.createTextNode(label));
    button.onclick=()=>selectPart(id);
    item.append(button);
    return item;
  }));
  selectPart(scope==='all'?'lens':'seat');
  interactive.select('');
}
function fillKey(id,list) {
  $(id).replaceChildren(...list.map(([,name],index)=>{
    const item=document.createElement('li');
    item.append(Object.assign(document.createElement('b'),{textContent:index+1}),document.createTextNode(name));
    return item;
  }));
}

async function start() {
  await loadPrinted();
  if(new URLSearchParams(location.search).has('sheet')) {
    $('normal').hidden=true; $('sheet').hidden=false;
    fillKey('system-key',OVERALL);
    fillKey('drive-key',AXIAL);
    makeViewer($('sheet-system'),'all',1,true,true);
    const drive=makeViewer($('sheet-drive'),'zoom',1,true,true);
    drive.view('side');
  } else {
    interactive=makeViewer($('interactive'));
    buildList();
    const spread=$('spread'), ghost=$('ghost');
    function setSpread(value) {
      spread.value=value;
      $('percent').textContent=value+'%';
      $('assembled').setAttribute('aria-pressed',value===0);
      $('exploded').setAttribute('aria-pressed',value===100);
      interactive.spread(value/100);
    }
    spread.oninput=()=>setSpread(Number(spread.value));
    $('assembled').onclick=()=>setSpread(0);
    $('exploded').onclick=()=>setSpread(100);
    ghost.onchange=()=>interactive.ghost(ghost.checked);
    for(const button of document.querySelectorAll('[data-scope]')) button.onclick=()=>{
      scope=button.dataset.scope;
      for(const sibling of document.querySelectorAll('[data-scope]')) sibling.setAttribute('aria-pressed',sibling===button);
      interactive.scope(scope);
      ghost.checked=scope!=='all';
      interactive.ghost(ghost.checked);
      buildList();
    };
    for(const button of document.querySelectorAll('[data-view]')) button.onclick=()=>interactive.view(button.dataset.view);
  }
  document.documentElement.dataset.ready='true';
}
start().catch(error=>{
  $('error').hidden=false;
  $('error').textContent='3D 场景加载失败。'+error.message;
  document.documentElement.dataset.ready='error';
  console.error(error);
});
