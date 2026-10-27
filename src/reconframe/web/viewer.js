(function () {
  const vertexSource = `
    attribute vec3 position;
    attribute vec3 color;
    uniform vec3 center;
    uniform mat3 rotation;
    uniform float scale;
    uniform float zoom;
    uniform float aspect;
    uniform vec2 pan;
    uniform float pointSize;
    varying vec3 pointColor;
    void main() {
      vec3 p = rotation * (position - center) / scale;
      gl_Position = vec4((p.x * zoom + pan.x) / aspect, p.y * zoom + pan.y, -p.z * 0.25, 1.0);
      gl_PointSize = pointSize;
      pointColor = color;
    }`;
  const fragmentSource = `
    precision mediump float;
    varying vec3 pointColor;
    void main() {
      vec2 d = gl_PointCoord - vec2(0.5);
      if (dot(d, d) > 0.25) discard;
      gl_FragColor = vec4(pointColor, 1.0);
    }`;
  const lineFragmentSource = `
    precision mediump float;
    varying vec3 pointColor;
    void main() { gl_FragColor = vec4(pointColor, 1.0); }`;

  function shader(gl, type, source) {
    const value = gl.createShader(type);
    gl.shaderSource(value, source); gl.compileShader(value);
    if (!gl.getShaderParameter(value, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(value));
    return value;
  }

  class PointCloudViewer {
    constructor(canvas) {
      this.canvas = canvas; this.count = 0; this.yaw = 0.65; this.pitch = -0.45;
      this.zoom = 0.85; this.pan = [0, 0]; this.pointSize = 2; this.drag = null;
      const gl = canvas.getContext('webgl', {antialias: false, alpha: false});
      if (!gl) throw new Error('WebGL is unavailable in this browser');
      this.gl = gl; this.program = gl.createProgram();
      gl.attachShader(this.program, shader(gl, gl.VERTEX_SHADER, vertexSource));
      gl.attachShader(this.program, shader(gl, gl.FRAGMENT_SHADER, fragmentSource));
      gl.linkProgram(this.program);
      if (!gl.getProgramParameter(this.program, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.program));
      this.lineProgram = gl.createProgram();
      gl.attachShader(this.lineProgram, shader(gl, gl.VERTEX_SHADER, vertexSource));
      gl.attachShader(this.lineProgram, shader(gl, gl.FRAGMENT_SHADER, lineFragmentSource));
      gl.linkProgram(this.lineProgram);
      if (!gl.getProgramParameter(this.lineProgram, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(this.lineProgram));
      this.positionBuffer = gl.createBuffer(); this.colorBuffer = gl.createBuffer();
      this.cameraPositionBuffer = gl.createBuffer(); this.cameraColorBuffer = gl.createBuffer();
      this.cameraCount = 0; this.showCameras = true;
      gl.clearColor(0.031, 0.035, 0.039, 1); gl.enable(gl.DEPTH_TEST);
      this.bindNavigation();
      this.observer = new ResizeObserver(() => this.draw()); this.observer.observe(canvas);
    }

    bindNavigation() {
      this.canvas.addEventListener('mousedown', event => {
        this.drag = {x: event.clientX, y: event.clientY, pan: event.button !== 0 || event.shiftKey};
        this.canvas.parentElement.classList.add('dragging');
      });
      window.addEventListener('mouseup', () => { this.drag = null; this.canvas.parentElement.classList.remove('dragging'); });
      window.addEventListener('mousemove', event => {
        if (!this.drag) return;
        const dx = event.clientX - this.drag.x, dy = event.clientY - this.drag.y;
        this.drag.x = event.clientX; this.drag.y = event.clientY;
        if (this.drag.pan) {
          this.pan[0] += dx / Math.max(1, this.canvas.clientWidth) * 2;
          this.pan[1] -= dy / Math.max(1, this.canvas.clientHeight) * 2;
        } else {
          this.yaw += dx * 0.008; this.pitch = Math.max(-1.55, Math.min(1.55, this.pitch + dy * 0.008));
        }
        this.draw();
      });
      this.canvas.addEventListener('wheel', event => {
        event.preventDefault(); this.zoom = Math.max(0.03, Math.min(100, this.zoom * Math.exp(-event.deltaY * 0.001))); this.draw();
      }, {passive: false});
      this.canvas.oncontextmenu = event => event.preventDefault();
    }

    reset() { this.yaw = 0.65; this.pitch = -0.45; this.zoom = 0.85; this.pan = [0, 0]; this.draw(); }
    setPointSize(value) { this.pointSize = Number(value); this.draw(); }
    setCameraVisibility(value) { this.showCameras = Boolean(value); this.draw(); }

    async load(metadata) {
      const response = await fetch(metadata.data_url);
      if (!response.ok) throw new Error(`Preview download failed (${response.status})`);
      const data = await response.arrayBuffer(), count = metadata.preview_point_count;
      if (data.byteLength !== count * metadata.record_size_bytes) throw new Error('Preview payload size does not match its metadata');
      let positions, colors;
      if (metadata.rgb_available) {
        positions = new Float32Array(count * 3); colors = new Uint8Array(count * 3);
        const view = new DataView(data);
        for (let index = 0; index < count; index += 1) {
          const source = index * 15, target = index * 3;
          positions[target] = view.getFloat32(source, true); positions[target + 1] = view.getFloat32(source + 4, true); positions[target + 2] = view.getFloat32(source + 8, true);
          colors[target] = view.getUint8(source + 12); colors[target + 1] = view.getUint8(source + 13); colors[target + 2] = view.getUint8(source + 14);
        }
      } else {
        positions = new Float32Array(data); colors = new Uint8Array(count * 3); colors.fill(194);
      }
      const min = metadata.bounds.min, max = metadata.bounds.max;
      this.center = min.map((value, index) => (value + max[index]) / 2);
      this.scale = Math.max(...min.map((value, index) => max[index] - value), 1e-9) * 0.6;
      const gl = this.gl;
      gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer); gl.bufferData(gl.ARRAY_BUFFER, positions, gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer); gl.bufferData(gl.ARRAY_BUFFER, colors, gl.STATIC_DRAW);
      const cameraPositions = [], cameraColors = [];
      const addLine = (a, b) => { cameraPositions.push(...a, ...b); cameraColors.push(255, 190, 75, 255, 190, 75); };
      const normalize = value => { const length=Math.hypot(...value)||1; return value.map(item=>item/length); };
      const cross = (a,b) => [a[1]*b[2]-a[2]*b[1],a[2]*b[0]-a[0]*b[2],a[0]*b[1]-a[1]*b[0]];
      (metadata.cameras || []).forEach(camera => {
        const c=camera.center, d=normalize(camera.direction), up=normalize(camera.up), right=normalize(cross(d,up)), s=camera.frustum_size;
        const target=c.map((value,index)=>value+d[index]*s), corners=[[-.7,-.5],[.7,-.5],[.7,.5],[-.7,.5]].map(([x,y])=>target.map((value,index)=>value+right[index]*s*x+up[index]*s*y));
        corners.forEach(corner=>addLine(c,corner)); for(let index=0;index<4;index+=1)addLine(corners[index],corners[(index+1)%4]); addLine(c,target);
      });
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cameraPositionBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(cameraPositions), gl.STATIC_DRAW);
      gl.bindBuffer(gl.ARRAY_BUFFER, this.cameraColorBuffer); gl.bufferData(gl.ARRAY_BUFFER, new Uint8Array(cameraColors), gl.STATIC_DRAW);
      this.cameraCount=cameraPositions.length/3;
      this.count = count; this.reset();
    }

    rotation() {
      const cy = Math.cos(this.yaw), sy = Math.sin(this.yaw), cp = Math.cos(this.pitch), sp = Math.sin(this.pitch);
      return new Float32Array([cy, sp * sy, cp * sy, 0, cp, -sp, -sy, sp * cy, cp * cy]);
    }

    draw() {
      const gl = this.gl, ratio = window.devicePixelRatio || 1;
      const width = Math.max(1, Math.round(this.canvas.clientWidth * ratio)), height = Math.max(1, Math.round(this.canvas.clientHeight * ratio));
      if (this.canvas.width !== width || this.canvas.height !== height) { this.canvas.width = width; this.canvas.height = height; }
      gl.viewport(0, 0, width, height); gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
      if (!this.count) return;
      gl.useProgram(this.program);
      const position = gl.getAttribLocation(this.program, 'position'); gl.bindBuffer(gl.ARRAY_BUFFER, this.positionBuffer); gl.enableVertexAttribArray(position); gl.vertexAttribPointer(position, 3, gl.FLOAT, false, 0, 0);
      const color = gl.getAttribLocation(this.program, 'color'); gl.bindBuffer(gl.ARRAY_BUFFER, this.colorBuffer); gl.enableVertexAttribArray(color); gl.vertexAttribPointer(color, 3, gl.UNSIGNED_BYTE, true, 0, 0);
      gl.uniform3fv(gl.getUniformLocation(this.program, 'center'), this.center); gl.uniformMatrix3fv(gl.getUniformLocation(this.program, 'rotation'), false, this.rotation());
      gl.uniform1f(gl.getUniformLocation(this.program, 'scale'), this.scale); gl.uniform1f(gl.getUniformLocation(this.program, 'zoom'), this.zoom);
      gl.uniform1f(gl.getUniformLocation(this.program, 'aspect'), width / height); gl.uniform2fv(gl.getUniformLocation(this.program, 'pan'), this.pan);
      gl.uniform1f(gl.getUniformLocation(this.program, 'pointSize'), this.pointSize * ratio); gl.drawArrays(gl.POINTS, 0, this.count);
      if (this.showCameras && this.cameraCount) {
        gl.useProgram(this.lineProgram);
        const linePosition=gl.getAttribLocation(this.lineProgram,'position'); gl.bindBuffer(gl.ARRAY_BUFFER,this.cameraPositionBuffer); gl.enableVertexAttribArray(linePosition); gl.vertexAttribPointer(linePosition,3,gl.FLOAT,false,0,0);
        const lineColor=gl.getAttribLocation(this.lineProgram,'color'); gl.bindBuffer(gl.ARRAY_BUFFER,this.cameraColorBuffer); gl.enableVertexAttribArray(lineColor); gl.vertexAttribPointer(lineColor,3,gl.UNSIGNED_BYTE,true,0,0);
        gl.uniform3fv(gl.getUniformLocation(this.lineProgram,'center'),this.center); gl.uniformMatrix3fv(gl.getUniformLocation(this.lineProgram,'rotation'),false,this.rotation());
        gl.uniform1f(gl.getUniformLocation(this.lineProgram,'scale'),this.scale); gl.uniform1f(gl.getUniformLocation(this.lineProgram,'zoom'),this.zoom); gl.uniform1f(gl.getUniformLocation(this.lineProgram,'aspect'),width/height); gl.uniform2fv(gl.getUniformLocation(this.lineProgram,'pan'),this.pan); gl.uniform1f(gl.getUniformLocation(this.lineProgram,'pointSize'),1);
        gl.drawArrays(gl.LINES,0,this.cameraCount);
      }
    }
  }
  window.ReconFramePointCloudViewer = PointCloudViewer;
}());
