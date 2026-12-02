const get = id => document.getElementById(id);
const rad = degrees => degrees * Math.PI / 180;
const wrap = (value, period) => (value % period + period) % period;
const ratios = { motor: 128, ring: 47.2 / 20 };
const unit = {
  motor: ['ZWO EAFN 电机', '机壳固定，Ø4 mm 输出轴负责转动。内部是步进电机和 128∶1 减速机构。', '通过两颗 M4 螺钉锁到 C2 后端，出轴插入联轴器小孔。'],
  coupler: ['4→6 mm 联轴器', '把两根不同直径的轴连起来传扭。弹性段允许少量安装误差。', 'Ø4 孔朝电机，Ø6 孔朝光轴。两端各用紧定件夹住，转起来时两根轴一起带动联轴器。'],
  stop: ['轴向限位环', '限位环锁在光轴上，随轴一起转，并通过后垫片限制光轴向前窜。', '放在联轴器和后轴承之间。外径名义 Ø12 mm，选件和垫片的实际叠厚需试装。'],
  stopScrew: ['限位环顶丝', '拧进去时，螺钉末端从侧面压紧 Ø6 光轴，使整个限位环固定在选定的轴向位置。', '螺钉在限位环自带的径向螺纹孔中。拧紧前先调整轴上的位置，保证轴转得顺。'],
  rearShim: ['后调整垫片 · Ø6 × Ø9', '隔开限位环和后轴承的防尘盖，把轴向接触留在可转动的内圈上。', '套过光轴，位于限位环与后 626ZZ 内圈之间。V7 清单名义厚度 1 mm。'],
  rearBearing: ['后轴承 · 626ZZ', '外圈固定在 C2。内圈随光轴转，钢珠在内外圈之间滚动。它与前轴承隔一段距离，共同稳住轴线。', '放进 C2 后端孔阶，内孔 Ø6 mm，外径 Ø19 mm，厚 6 mm。'],
  frontBearing: ['前轴承 · 626ZZ', '这个支点靠近齿轮，承担齿轮啮合带来的侧向载荷，并与后轴承共同限制光轴倾斜。', '放进 C2 前端孔阶，两侧接触关系按内圈与外圈分别检查。'],
  frontShim: ['前调整垫片 · Ø6 × Ø9', '隔开齿轮轮毂与轴承防尘盖，配合限位环调整轴向间隙。', '示意位置在前轴承内圈与齿轮轮毂之间。厚度以装好的实际间隙为准。'],
  shaft: ['304 光轴 · Ø6 × 60 mm', '联轴器带它转，轴承托住它，小齿轮和磁铁都随它转。', '穿过前后轴承和调整垫片。后端插进联轴器，前端穿过小齿轮并留出贴磁铁的位置。'],
  pinion: ['50T 小齿轮 · m0.8', '把光轴的转动传给镜头大齿圈。大齿圈反向转动，角速度约为光轴的 1/2.36。', 'Ø6 孔套上光轴，带顶丝的轮毂朝电机。图中齿宽按 V7 的 5 mm 名义值。'],
  pinionScrew: ['小齿轮顶丝', '顶丝末端从侧面压紧光轴，把光轴扭矩传给齿轮，同时固定齿轮在轴上的前后位置。', '顶丝拧入齿轮凸台的径向螺纹孔。齿轮对齐镜头齿圈后再锁紧。'],
  magnet: ['轴端磁铁 · 径向充磁', '直径两边分别是 N 和 S。磁铁转过多少，磁场方向就跟着转过多少。', 'Ø6 × 2.5 mm 磁铁贴在光轴端面并对中，磁铁与芯片之间留气隙。'],
  pcb: ['AS5048A 编码器', '芯片检测磁场方向，给出光轴的单圈绝对角。点「磁编码器」可以模拟断电后转轴。', '板固定在 C5。芯片、磁铁与光轴同轴，V7 名义气隙 1.2 mm，实际取值随模块与实装调整。'],
  seat: ['C2 电机与轴承座', '电机和两颗轴承都装到这个件上，由它维持三者的同轴关系。', '背面用 M4 安装电机，两端孔阶放入轴承外圈。底部用 M5 与 C1 连接。'],
  stand: ['C1 面包板支架', '把驱动模块的受力送到面包板。横向滑槽允许移动 C2，调小齿轮与镜头齿圈的距离。', '底部用 M6 锁面包板。预紧 C2，调好啮合和侧向防退顶丝，再锁紧连接螺钉。'],
  bridge: ['C5 编码器桥盖', '支撑固定的编码器板，单边支腿绕过转动的小齿轮。', '从前侧用两颗 M3 固定在 C2 上，芯片朝向轴端磁铁。'],
  zoomRing: ['镜头齿圈', '闭合齿圈抱紧变焦环。被小齿轮拨动时，它带动镜头自身的变焦环。', '从镜头前端套入，对齐小齿轮的齿宽。图中只显示齿圈，轴角与真实焦距靠标定对应。']
};
const partButtons = [
  ['motor','EAFN 电机'],['coupler','联轴器'],['shaft','Ø6 光轴'],['pinion','50T 小齿轮'],
  ['pinionScrew','齿轮顶丝'],['stopScrew','限位环顶丝'],['stop','限位环'],['zoomRing','镜头齿圈'],
  ['rearBearing','后 626ZZ'],['frontBearing','前 626ZZ'],['rearShim','后垫片'],['frontShim','前垫片'],
  ['seat','C2 轴承座'],['stand','C1 底支架'],['bridge','C5 桥盖'],['magnet','径向磁铁'],['pcb','AS5048A']
];

function shaftViewer(container, onPick) {
  const scene = new THREE.Scene();
  const camera = new THREE.OrthographicCamera(-1,1,1,-1,.1,4000);
  const renderer = new THREE.WebGLRenderer({antialias:true,alpha:true});
  renderer.outputColorSpace = THREE.SRGBColorSpace;
  renderer.toneMapping = THREE.ACESFilmicToneMapping;
  renderer.setPixelRatio(Math.min(devicePixelRatio || 1, 1.75));
  renderer.domElement.setAttribute('aria-label','完整单侧驱动装配，部件说明可从右侧选择');
  container.prepend(renderer.domElement);

  scene.add(new THREE.HemisphereLight(0xe4f2ff,0x6e879c,2.4));
  const key = new THREE.DirectionalLight(0xffeace,2.35);
  key.position.set(-170,290,215);
  scene.add(key);
  const rim = new THREE.DirectionalLight(0xb5e5ff,1.15);
  rim.position.set(250,95,-125);
  scene.add(rim);
  const parts = new Map();
  for(const object of makeWorld(scene)) {
    const data = object.userData;
    if(data.side==='zoom'||data.id==='zoomRing') parts.set(data.id,object);
    else scene.remove(object);
  }

  const mountSetScrew = (target, id, lift) => {
    const parent = parts.get(target);
    const screwMesh = parent.children.at(-1);
    const { center, axialOffset } = parent.userData;
    const identity = new THREE.Group();
    identity.position.copy(center);
    identity.add(screwMesh);
    scene.add(identity);
    identity.userData = {id,center:center.clone(),axialOffset:axialOffset.clone().add(V(0,lift,0))};
    parts.set(id,identity);
  };
  mountSetScrew('pinion','pinionScrew',26);
  mountSetScrew('stop','stopScrew',35);
  const ringPart = parts.get('zoomRing');
  ringPart.userData.axialOffset = V(-28,-22,57);
  const indicator = box(.75,.65,6.5,2.0,0,5.5,0x25566a);
  parts.get('motor').add(indicator);
  parts.get('shaft').add(box(.8,.7,26,3,0,8,0x3c7581));
  parts.get('zoomRing').add(box(1.7,5,8,0,47.4,0,0xc0fff4));
  for(const id of ['rearBearing','frontBearing']) {
    parts.get(id).add(box(.6,1.1,.8,3.5,0,3.1,0x5bd1c5));
  }

  const base = new Map();
  const materials = new Map();
  const bearingMarkers = ['rearBearing','frontBearing'].map(id=>parts.get(id).children.at(-1));
  const cachedBounds = new Map();
  for(const [id,object] of parts) {
    object.traverse(node=>{if(node.isMesh) base.set(node,node.material);});
    const bounds = new THREE.Box3().setFromObject(object);
    bounds.translate(object.position.clone().negate());
    if(['zoomRing','shaft','pinion','pinionScrew','stopScrew','coupler','stop','magnet'].includes(id)) {
      const radius = Math.max(Math.hypot(bounds.min.x,bounds.min.y),Math.hypot(bounds.max.x,bounds.max.y));
      bounds.min.set(-radius,-radius,bounds.min.z);
      bounds.max.set(radius,radius,bounds.max.z);
    }
    cachedBounds.set(object,bounds);
  }

  const dashedGeometry = new THREE.BufferGeometry().setFromPoints([V(),V()]);
  const centerLine = new THREE.Line(dashedGeometry, new THREE.LineDashedMaterial({color:0x839ba4,dashSize:4,gapSize:4,transparent:true,opacity:.8}));
  scene.add(centerLine);
  const arrows = [
    new THREE.ArrowHelper(V(0,-1,0),V(),31,0xf5a15c,6,4),
    new THREE.ArrowHelper(V(0,-1,0),V(),12,0xf5a15c,4,2.8),
    new THREE.ArrowHelper(V(0,1,0),V(),12,0xf5a15c,4,2.8)
  ];
  arrows.forEach(item=>scene.add(item));
  let spread = 0;
  let width = 0;
  let height = 0;
  let selected = 'shaft';
  let ghost = true;
  let force = false;
  let zoom = 1;
  const view = V(-1,.49,.28).normalize();
  const textLayer = get('scene-labels');
  const tag = document.createElement('span');
  tag.className = 'scene-label';
  textLayer.append(tag);

  function draw() {
    if(!width || !height || !container.clientWidth) return;
    renderer.render(scene,camera);
    container.dataset.triangles = renderer.info.render.triangles;
    const position = new THREE.Box3().setFromObject(parts.get(selected)).getCenter(V()).project(camera);
    tag.textContent = unit[selected][0];
    tag.style.left = Math.min(width-75,Math.max(75,(position.x+1)*width/2))+'px';
    tag.style.top = Math.min(height-45,Math.max(47,(1-position.y)*height/2-23))+'px';
    tag.hidden = Math.abs(position.x)>1.07 || Math.abs(position.y)>1.07;
  }

  function frame() {
    if (!container.clientWidth) return;
    width = container.clientWidth;
    height = container.clientHeight;
    renderer.setSize(width,height,false);
    const extent = new THREE.Box3();
    const visibleBounds = [];
    for(const [object, cached] of cachedBounds) {
      const box = cached.clone().translate(object.position);
      extent.union(box);
      visibleBounds.push(box);
    }
    const center = extent.getCenter(V());
    camera.position.copy(center).addScaledVector(view,920);
    camera.lookAt(center);
    camera.updateMatrixWorld();
    const aligned = new THREE.Box3();
    for(const b of visibleBounds) {
      for(const x of [b.min.x,b.max.x]) for(const y of [b.min.y,b.max.y]) for(const z of [b.min.z,b.max.z]) {
        aligned.expandByPoint(V(x,y,z).applyMatrix4(camera.matrixWorldInverse));
      }
    }
    const size = aligned.getSize(V());
    const mid = aligned.getCenter(V());
    const aspect = width/height;
    const halfHeight = Math.max(size.y/2,size.x/(2*aspect))*1.21/zoom;
    camera.left = mid.x - halfHeight*aspect;
    camera.right = mid.x + halfHeight*aspect;
    camera.top = mid.y + halfHeight;
    camera.bottom = mid.y - halfHeight;
    camera.updateProjectionMatrix();
    draw();
  }

  function dress() {
    for(const [id,object] of parts) object.traverse(mesh=>{
      if(!mesh.isMesh) return;
      const original = base.get(mesh);
      const faded = ghost && ['seat','bridge'].includes(id) || id==='zoomRing' && selected!==id;
      const emphasized = selected===id;
      const showForce = force && ['rearBearing','frontBearing'].includes(id);
      const cache = [original.id,faded,emphasized,showForce,id==='zoomRing'].join('|');
      if(!materials.has(cache)) {
        const copy = original.clone();
        copy.transparent = faded;
        copy.depthWrite = !faded;
        copy.opacity = faded ? (id==='zoomRing'?.47:emphasized?.48:.20) : 1;
        copy.emissive.setHex(showForce?0xa8410d:emphasized?0x594121:0);
        copy.emissiveIntensity = showForce?.75:emphasized?.55:0;
        materials.set(cache,copy);
      }
      mesh.material = materials.get(cache);
    });
    draw();
  }

  function separate(amount) {
    spread = amount;
    for(const object of parts.values()) {
      object.position.copy(object.userData.center).addScaledVector(object.userData.axialOffset,amount);
    }
    const eaf = parts.get('motor').position;
    const pcb = parts.get('pcb').position;
    const markers = centerLine.geometry.attributes.position;
    markers.setXYZ(0,eaf.x,eaf.y,eaf.z+11);
    markers.setXYZ(1,pcb.x,pcb.y,pcb.z+5);
    markers.needsUpdate = true;
    centerLine.geometry.computeBoundingSphere();
    centerLine.computeLineDistances();
    centerLine.visible = amount>.03;
    positionLoad();
    frame();
  }

  function positionLoad() {
    const gear = parts.get('pinion').position;
    arrows[0].position.copy(gear).add(V(9,54,0));
    arrows[1].position.copy(parts.get('rearBearing').position).add(V(2,-4,0));
    arrows[2].position.copy(parts.get('frontBearing').position).add(V(2,-26,0));
    for(const item of arrows) item.visible = force && spread<.08;
  }

  function rotate(degrees) {
    const a = rad(degrees);
    for(const id of ['shaft','coupler','stop','stopScrew','rearShim','frontShim','magnet','pinionScrew']) {
      parts.get(id).rotation.z = a;
    }
    parts.get('pinion').rotation.z = a+.022;
    parts.get('zoomRing').rotation.z = -a/ratios.ring;
    indicator.position.set(2*Math.cos(a),2*Math.sin(a),5.5);
    indicator.rotation.z = a;
    for(const mark of bearingMarkers) {
      mark.position.set(3.5*Math.cos(a),3.5*Math.sin(a),3.1);
      mark.rotation.z = a;
    }
    draw();
  }

  const canvas = renderer.domElement;
  let pointer;
  canvas.addEventListener('pointerdown',e=>{
    pointer={x:e.clientX,y:e.clientY,dragged:false};
    canvas.setPointerCapture(e.pointerId);
  });
  canvas.addEventListener('pointermove',e=>{
    if(!pointer) return;
    const dx=e.clientX-pointer.x, dy=e.clientY-pointer.y;
    if(!dx&&!dy) return;
    pointer={x:e.clientX,y:e.clientY,dragged:true};
    const angles=new THREE.Spherical().setFromVector3(view);
    angles.theta-=dx*.008;
    angles.phi=Math.min(Math.PI-.02,Math.max(.02,angles.phi-dy*.008));
    view.setFromSpherical(angles);
    frame();
  });
  canvas.addEventListener('pointercancel',()=>{pointer=null;});
  canvas.addEventListener('pointerup',e=>{
    if(!pointer) return;
    const dragged=pointer.dragged;
    pointer=null;
    if(dragged) return;
    const offset=canvas.getBoundingClientRect();
    const cursor=new THREE.Vector2((e.clientX-offset.left)*2/width-1,1-(e.clientY-offset.top)*2/height);
    const ray=new THREE.Raycaster();
    ray.setFromCamera(cursor,camera);
    const targets=[...parts.values()].filter(o=>!ghost||!['seat','bridge','zoomRing'].includes(o.userData.id));
    const hit=ray.intersectObjects(targets,true)[0];
    if(!hit) return;
    let object=hit.object;
    while(object.parent!==scene) object=object.parent;
    onPick(object.userData.id);
  });
  canvas.addEventListener('wheel',e=>{
    e.preventDefault();
    zoom=Math.min(4.6,Math.max(.65,zoom*Math.exp(-e.deltaY*.0016)));
    frame();
  },{passive:false});
  new ResizeObserver(frame).observe(container);
  separate(0);
  dress();
  return {
    disperse: separate,
    rotate,
    material(transparent) { ghost=transparent; dress(); },
    highlight(id) { selected=id; dress(); },
    loads(show) { force=show; positionLoad(); dress(); },
    mode(orthographic) { view.set(-1,orthographic?.08:.49,orthographic?.07:.28).normalize(); zoom=1; frame(); }
  };
}

const DRAW = {
  ink:'#edf3f3', sub:'#afc1c7', edge:'#54717f', blue:'#74d9d3',
  gold:'#ffcb82', dark:'#17242b', brass:'#463827', red:'#d95e62'
};

function sketch(canvas, paint) {
  const width = canvas.clientWidth, height = canvas.clientHeight;
  if(!width||!height) return;
  const resolution = Math.min(devicePixelRatio||1,2);
  canvas.width = width*resolution;
  canvas.height = height*resolution;
  const ctx = canvas.getContext('2d');
  ctx.scale(resolution,resolution);
  ctx.lineWidth = 1.4;
  const angular = (x,y,r,a) => [x+r*Math.cos(a),y+r*Math.sin(a)];
  const pen = {
    line(x1,y1,x2,y2,color=DRAW.edge,width=1.4) {
      ctx.beginPath();
      ctx.moveTo(x1,y1);
      ctx.lineTo(x2,y2);
      ctx.strokeStyle=color;
      ctx.lineWidth=width;
      ctx.stroke();
    },
    circle(x,y,r,{fill=null,edge=DRAW.edge,width=1.4}={}) {
      ctx.beginPath();
      ctx.arc(x,y,r,0,Math.PI*2);
      if(fill) { ctx.fillStyle=fill; ctx.fill(); }
      if(edge) { ctx.strokeStyle=edge; ctx.lineWidth=width; ctx.stroke(); }
    },
    rect(x,y,w,h,fill,edge=DRAW.edge,r=4) {
      ctx.beginPath();
      ctx.roundRect(x,y,w,h,r);
      ctx.fillStyle=fill;
      ctx.fill();
      ctx.strokeStyle=edge;
      ctx.lineWidth=1.35;
      ctx.stroke();
    },
    text(content,x,y,secondary=false,color=secondary?DRAW.sub:DRAW.ink) {
      ctx.font=(secondary?'12px':'14px')+' Inter, "Microsoft YaHei UI", sans-serif';
      ctx.fillStyle=color;
      ctx.textAlign='center';
      ctx.textBaseline='middle';
      ctx.fillText(content,x,y);
    },
    arrow(x1,y1,x2,y2,color=DRAW.blue) {
      pen.line(x1,y1,x2,y2,color,2);
      const a=Math.atan2(y2-y1,x2-x1);
      pen.line(x2,y2,...angular(x2,y2,8,a+2.67),color,2);
      pen.line(x2,y2,...angular(x2,y2,8,a-2.67),color,2);
    },
    sector(x,y,r,a0,a1,fill) {
      ctx.beginPath();
      ctx.moveTo(x,y);
      ctx.arc(x,y,r,a0,a1);
      ctx.closePath();
      ctx.fillStyle=fill;
      ctx.fill();
    },
    angular
  };
  paint(pen,width,height);
}

function renderMotor(steps) {
  sketch(get('motor-canvas'),(p,w,h)=>{
    const stacked=w<525;
    const x=stacked?w/2:w*.28;
    const y=stacked?114:h*.49;
    const r=stacked?48:70;
    const phase=wrap(steps,4);
    const phaseNames=['A+','B+','A−','B−'];
    const theta=rad(steps*7.5);
    p.text('定子线圈依次通电',x,22);
    p.circle(x,y,r+5,{fill:DRAW.dark});
    for(let i=0;i<4;i++) {
      const a=i*Math.PI/2-Math.PI/2;
      const [bx,by]=p.angular(x,y,r+20,a);
      const active=i===phase;
      p.rect(bx-17,by-13,34,26,active?DRAW.brass:DRAW.dark,active?DRAW.gold:DRAW.edge,4);
      p.text(phaseNames[i],bx,by,true,active?DRAW.gold:DRAW.sub);
    }
    p.circle(x,y,r-9,{fill:'#2c414b',edge:DRAW.blue});
    for(let i=0;i<12;i++) {
      const a=theta+i*Math.PI/6;
      p.line(...p.angular(x,y,r-14,a),...p.angular(x,y,r-8,a),DRAW.blue,2);
    }
    p.arrow(x,y,...p.angular(x,y,r-20,theta-Math.PI/2),DRAW.gold);
    p.text('转子',x,y+9,true);
    p.text('每步 7.5°',x,stacked?207:y+r+52,true);

    const dx=stacked?w*.28:w*.65, dy=stacked?h-79:y;
    const ww=stacked?104:110;
    if(!stacked) p.arrow(x+r+46,y,dx-ww/2-8,dy,DRAW.gold);
    else p.line(w/2,227,w/2,253,DRAW.edge);
    p.rect(dx-ww/2,dy-37,ww,74,'#273640',DRAW.gold);
    p.text('减速齿轮组',dx,dy-8);
    p.text('128∶1',dx,dy+14,true,DRAW.gold);

    const outX=stacked?w*.76:w*.9, outY=dy, outR=stacked?27:35;
    p.arrow(dx+ww/2+4,dy,outX-outR-5,dy,DRAW.gold);
    p.circle(outX,outY,outR,{fill:DRAW.dark,edge:DRAW.blue});
    p.arrow(outX,outY,...p.angular(outX,outY,outR-7,theta/ratios.motor-Math.PI/2),DRAW.blue);
    p.text('Ø4 出轴',outX,outY+outR+18,true);
  });
}

function renderEncoder(degrees,powered) {
  sketch(get('encoder-canvas'),(p,w,h)=>{
    const stacked=w<540;
    const x=stacked?w/2:w*.28;
    const y=stacked?111:h*.51;
    const r=stacked?50:68;
    const theta=rad(degrees);
    p.text('沿光轴看磁铁和芯片',x,22);
    p.sector(x,y,r,theta-Math.PI/2,theta+Math.PI/2,DRAW.red);
    p.sector(x,y,r,theta+Math.PI/2,theta+Math.PI*1.5,'#305b9a');
    p.circle(x,y,r,{edge:'#a8bec6'});
    p.text('N',...p.angular(x,y,r*.67,theta),false);
    p.text('S',...p.angular(x,y,-r*.67,theta),false);
    p.arrow(...p.angular(x,y,-r*.40,theta),...p.angular(x,y,r*.40,theta),'#fff0cb');
    for(let i=0;i<4;i++) {
      const [hx,hy]=p.angular(x,y,r+15,Math.PI/4+i*Math.PI/2);
      p.circle(hx,hy,4.5,{fill:powered?DRAW.blue:DRAW.dark,edge:powered?DRAW.blue:DRAW.edge});
    }
    p.text(powered?'霍尔检测位置固定':'霍尔检测已断电',x,y+r+32,true);

    const dx=stacked?w/2:w*.73, dy=stacked?h-98:y;
    p.text('从侧面看安装位置',dx,stacked?h-165:22);
    for(const offset of [-11,11]) p.line(dx-91,dy+offset,dx-40,dy+offset,DRAW.sub,2);
    p.rect(dx-39,dy-24,14,48,DRAW.red,DRAW.red,2);
    p.line(dx-24,dy-21,dx+7,dy-21,DRAW.edge);
    p.line(dx-24,dy+21,dx+7,dy+21,DRAW.edge);
    p.rect(dx+8,dy-21,12,42,powered?'#385f64':DRAW.dark,powered?DRAW.blue:DRAW.edge,2);
    p.rect(dx+20,dy-36,15,72,'#284741','#5b9985',2);
    p.text('磁铁',dx-39,dy+43,true);
    p.text('AS5048A',dx+38,dy+53,true);
    p.text('名义气隙',dx-9,dy-46,true);
    p.text('1.2 mm',dx-9,dy-31,true,DRAW.gold);
  });
}

function renderBearing(degrees) {
  sketch(get('bearing-canvas'),(p,w,h)=>{
    const x=w/2, y=68, r=Math.min(43,w*.22);
    const angle=rad(degrees);
    p.text('626ZZ · 去盖端视',x,11,true);
    p.circle(x,y,r,{fill:'#4a5a62',edge:DRAW.sub});
    p.circle(x,y,r*.82,{fill:DRAW.dark,edge:DRAW.edge});
    p.circle(x,y,r*.59,{fill:'#345e63',edge:DRAW.blue});
    p.circle(x,y,r*.41,{fill:'#2d464c',edge:DRAW.blue});
    for(let i=0;i<8;i++) {
      const point=p.angular(x,y,r*.71,i*Math.PI/4+angle*.4);
      p.circle(...point,r*.086,{fill:'#cddae0',edge:'#99b1bb'});
    }
    for(let i=0;i<3;i++) {
      const a=i*2*Math.PI/3;
      p.line(...p.angular(x,y,r*.91,a),...p.angular(x,y,r*1.10,a),DRAW.sub,2);
    }
    p.arrow(x,y,...p.angular(x,y,r*.37,angle-Math.PI/2),DRAW.gold);
    p.text('外圈固定 · 内圈和光轴同转',x,h-21,true);
  });
}

let activePanel = 'mechanical';
let drive;
let mechanicalAngle=35;
let mechanicalPlayback=0;
let mechanicalStart=0;
let rotationDirection=1;
let motorSteps=0;
let motorPlayback=0;
let encoderPowered=true;

function setMechanicalAngle(angle) {
  mechanicalAngle=Math.max(0,Math.min(210,angle));
  get('angle').value=Math.round(mechanicalAngle);
  get('shaft-value').textContent=mechanicalAngle.toFixed(1)+'°';
  get('ring-value').textContent=(-mechanicalAngle/ratios.ring).toFixed(1)+'°';
  drive.rotate(mechanicalAngle);
  if(!get('bearing-canvas').hidden) renderBearing(mechanicalAngle);
}

function stopMechanical() {
  cancelAnimationFrame(mechanicalPlayback);
  mechanicalPlayback=0;
  mechanicalStart=0;
  get('play').textContent='播放传动';
  get('play').setAttribute('aria-pressed','false');
}

function playMechanical(now) {
  if(!mechanicalStart) mechanicalStart=now;
  let next=mechanicalAngle+rotationDirection*Math.min(50,now-mechanicalStart)*.060;
  mechanicalStart=now;
  if(next>=210||next<=0) rotationDirection*=-1;
  setMechanicalAngle(next);
  mechanicalPlayback=requestAnimationFrame(playMechanical);
}

function updateMotor() {
  get('motor-steps').textContent=motorSteps;
  get('rotor-value').textContent=(motorSteps*7.5).toFixed(1)+'°';
  get('motor-output').textContent=(motorSteps*7.5/ratios.motor).toFixed(3)+'°';
  renderMotor(motorSteps);
}

function stopMotor() {
  clearInterval(motorPlayback);
  motorPlayback=0;
  get('step-play').textContent='连续走步';
  get('step-play').setAttribute('aria-pressed','false');
}

function updateEncoder() {
  const angle=Number(get('encoder-angle').value);
  get('power-value').textContent=encoderPowered?'上电':'断电';
  get('encoder-read').textContent=encoderPowered?angle.toFixed(1)+'°':'—';
  get('encoder-code').textContent=encoderPowered?Math.floor(angle*16384/360):'—';
  get('encoder-power').textContent=encoderPowered?'模拟断电':'恢复供电';
  get('encoder-power').setAttribute('aria-pressed',String(encoderPowered));
  renderEncoder(angle,encoderPowered);
}

function pick(id) {
  const [name,purpose,assembly]=unit[id];
  get('part-name').textContent=name;
  get('part-purpose').textContent=purpose;
  get('part-assembly').textContent=assembly;
  get('bearing-canvas').hidden=!['rearBearing','frontBearing'].includes(id);
  if(!get('bearing-canvas').hidden) renderBearing(mechanicalAngle);
  for(const button of get('pieces').children) button.setAttribute('aria-pressed',String(button.dataset.part===id));
  drive.highlight(id);
}

function run() {
  drive=shaftViewer(get('stage'),pick);
  const spread=get('spread'), load=get('load');
  function setSpread(value) {
    spread.value=value;
    get('assembly').setAttribute('aria-pressed',String(value===0));
    get('explode').setAttribute('aria-pressed',String(value===100));
    if(value>0 && load.getAttribute('aria-pressed')==='true') {
      load.setAttribute('aria-pressed','false');
      drive.loads(false);
    }
    drive.disperse(value/100);
  }
  for(const [id,label] of partButtons) {
    const button=document.createElement('button');
    button.type='button';
    button.textContent=label;
    button.dataset.part=id;
    button.onclick=()=>{
      if(Number(spread.value)===0 && ['pinionScrew','stopScrew','rearShim','frontShim'].includes(id)) setSpread(75);
      pick(id);
    };
    get('pieces').append(button);
  }
  pick('shaft');
  setMechanicalAngle(mechanicalAngle);
  spread.oninput=()=>setSpread(Number(spread.value));
  get('assembly').onclick=()=>setSpread(0);
  get('explode').onclick=()=>setSpread(100);
  get('ghost').onchange=e=>drive.material(e.target.checked);
  load.onclick=()=>{
    const show=load.getAttribute('aria-pressed')!=='true';
    load.setAttribute('aria-pressed',String(show));
    if(show) setSpread(0);
    drive.loads(show);
  };
  get('side').onclick=()=>drive.mode(true);
  get('iso').onclick=()=>drive.mode(false);
  get('angle').oninput=e=>{stopMechanical();setMechanicalAngle(Number(e.target.value));};
  get('play').onclick=()=>{
    if(mechanicalPlayback) {stopMechanical();return;}
    get('play').textContent='暂停';
    get('play').setAttribute('aria-pressed','true');
    mechanicalPlayback=requestAnimationFrame(playMechanical);
  };
  get('step-back').onclick=()=>{motorSteps--;updateMotor();};
  get('step-forward').onclick=()=>{motorSteps++;updateMotor();};
  get('step-reset').onclick=()=>{stopMotor();motorSteps=0;updateMotor();};
  get('step-play').onclick=()=>{
    if(motorPlayback) {stopMotor();return;}
    get('step-play').textContent='暂停走步';
    get('step-play').setAttribute('aria-pressed','true');
    motorPlayback=setInterval(()=>{motorSteps++;updateMotor();},260);
  };
  get('encoder-angle').oninput=updateEncoder;
  get('encoder-power').onclick=()=>{encoderPowered=!encoderPowered;updateEncoder();};
  for(const button of document.querySelectorAll('nav [data-panel]')) button.onclick=()=>{
    const next=button.dataset.panel;
    if(next===activePanel) return;
    stopMechanical();
    stopMotor();
    activePanel=next;
    for(const item of document.querySelectorAll('nav [data-panel]')) {
      const current=item.dataset.panel===next;
      item.setAttribute('aria-pressed',String(current));
      get(item.dataset.panel).hidden=!current;
    }
    if(next==='motor') updateMotor();
    if(next==='encoder') {
      get('encoder-angle').value=mechanicalAngle.toFixed(1);
      updateEncoder();
    }
  };
  const resize=new ResizeObserver(()=>{
    if(activePanel==='motor') renderMotor(motorSteps);
    if(activePanel==='encoder') renderEncoder(Number(get('encoder-angle').value),encoderPowered);
    if(activePanel==='mechanical'&&!get('bearing-canvas').hidden) renderBearing(mechanicalAngle);
  });
  resize.observe(get('motor-canvas'));
  resize.observe(get('encoder-canvas'));
  resize.observe(get('bearing-canvas'));
  document.documentElement.dataset.ready='true';
}

loadPrinted().then(run).catch(error=>{
  get('error').hidden=false;
  get('error').textContent='加载传动模型时出错。'+error.message;
  document.documentElement.dataset.ready='error';
  console.error(error);
});
