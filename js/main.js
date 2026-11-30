const state = {
    personPos: { x: 0.5, y: 0.5 },
    personVel: { x: 0, y: 0 },
    personIntensity: 0,
    humanVibration: 0,
    trainVibration: 0,
    trainPhase: 0,
    cells: [],
    capture: null,
    prevFrame: null,
    isCameraActive: false
};

const PARTICLE_ZONE = {
    x: 0.05, 
    y: 0.1,  
    w: 0.9,  
    h: 0.5   
};

function setup() {
    let canvas = createCanvas(windowWidth, windowHeight);
    canvas.parent('app-container');
    canvas.style('position', 'absolute');
    canvas.style('top', '0');
    canvas.style('left', '0');
    canvas.style('z-index', '10');
    canvas.style('pointer-events', 'none');

    try {
        state.capture = createCapture(VIDEO);
        state.capture.size(64, 48);
        state.capture.hide();
    } catch (e) {
        console.error("Camera initialization error:", e);
    }

    state.prevFrame = createGraphics(64, 48);
    
    for (let i = 0; i < 60; i++) {
        state.cells.push(new Cell());
    }
}

function draw() {
    // 1. Clear the canvas and maintain background
    clear();
    
    // 2. Update state logic
    processCamera();
    simulateTrain();
    
    // 3. DRAW WAVEFORMS FIRST (or at least independently)
    // We call these as separate functions. They use their own clipping masks.
    drawWaveform('human-zone', state.humanVibration, 'human');
    drawWaveform('train-zone', state.trainVibration, 'train');
    
    // 4. DRAW CELLS
    push();
    let clipX = PARTICLE_ZONE.x * width;
    let clipY = PARTICLE_ZONE.y * height;
    let clipW = PARTICLE_ZONE.w * width;
    let clipH = PARTICLE_ZONE.h * height;
    
    drawingContext.save();
    drawingContext.beginPath();
    drawingContext.rect(clipX, clipY, clipW, clipH);
    drawingContext.clip();
    
    state.cells.forEach(cell => {
        cell.update(state.humanVibration, state.trainVibration, state.personPos, state.personVel, state.personIntensity);
        cell.display();
    });
    drawingContext.restore();
    pop();
}

function processCamera() {
    if (!state.capture) return;
    if (state.capture.width === 0) return;

    state.capture.loadPixels();
    state.prevFrame.loadPixels();
    
    let totalDiff = 0;
    let centerX = 0;
    let centerY = 0;
    let motionPixels = 0;
    
    for (let y = 0; y < 48; y++) {
        for (let x = 0; x < 64; x++) {
            let i = (y * 64 + x) * 4;
            if (i >= state.capture.pixels.length) continue;
            
            let r = abs(state.capture.pixels[i] - state.prevFrame.pixels[i]);
            let g = abs(state.capture.pixels[i+1] - state.prevFrame.pixels[i+1]);
            let b = abs(state.capture.pixels[i+2] - state.prevFrame.pixels[i+2]);
            let diff = r + g + b;
            
            if (diff > 120) { 
                centerX += x;
                centerY += y;
                motionPixels++;
                totalDiff += diff;
            }
        }
    }
    
    if (motionPixels > 0) {
        let newX = 1 - (centerX / motionPixels / 64);
        let newY = centerY / motionPixels / 48;
        state.personVel.x = (newX - state.personPos.x) * 10;
        state.personVel.y = (newY - state.personPos.y) * 10;
        state.personPos.x = lerp(state.personPos.x, newX, 0.2);
        state.personPos.y = lerp(state.personPos.y, newY, 0.2);
        state.personIntensity = lerp(state.personIntensity, totalDiff / (motionPixels * 500), 0.1);
    } else {
        state.personIntensity = lerp(state.personIntensity, 0, 0.05);
        state.personVel.x *= 0.9;
        state.personVel.y *= 0.9;
    }
    
    state.humanVibration = lerp(state.humanVibration, state.personIntensity, 0.1);
    state.prevFrame.copy(state.capture, 0, 0, 64, 48, 0, 0, 64, 48);
}

function simulateTrain() {
    state.trainPhase += 0.005;
    let envelope = sin(state.trainPhase) * 0.5 + 0.5;
    state.trainVibration = lerp(state.trainVibration, envelope * 2, 0.05);
}

function drawWaveform(zoneId, intensity, type) {
    const element = document.getElementById(zoneId);
    if (!element) return;
    
    const rect = element.getBoundingClientRect();
    const w = rect.width;
    const h = rect.height;
    const x = rect.left;
    const y = rect.top;
    
    push();
    // Ensure we are drawing in the correct coordinate space
    drawingContext.save();
    drawingContext.beginPath();
    drawingContext.rect(x, y, w, h);
    drawingContext.clip();
    
    stroke(255, 165, 0, 200);
    noFill();
    strokeWeight(1.2);
    
    beginShape();
    for (let i = 0; i <= w; i += 2) {
        let normalizedX = i / w;
        let angle = normalizedX * TWO_PI * 2;
        
        let offset = 0;
        if (type === 'human') {
            // Irregular, spiky human movement
            // Base ripple + random spikes + fine jitter
            let baseline = sin(angle + frameCount * 0.05) * (intensity * 8);
            let jitter = (random() - 0.5) * intensity * 12;
            let spike = (random() > 0.98) ? (random() - 0.5) * intensity * 50 : 0;
            let detail = sin(angle * 15 + frameCount * 0.4) * (intensity * 4);
            offset = baseline + jitter + spike + detail;
        } else {
            // Complex train vibration signal
            let baseline = sin(angle * 6 + frameCount * 0.2) * (intensity * 10);
            let noiseVal = noise(normalizedX * 12, frameCount * 0.06);
            let spike = (noiseVal > 0.75) ? (noiseVal - 0.75) * 60 * intensity : 0;
            let jitter = (random() - 0.5) * intensity * 8;
            offset = baseline + spike + jitter;
        }
        
        // Final Y position: Center of rectangle + offset (constrained)
        let finalY = (h/2) + constrain(offset, -h/2 + 2, h/2 - 2);
        vertex(x + i, y + finalY);
    }
    endShape();
    
    drawingContext.restore();
    pop();
}

class Cell {
    constructor() {
        this.init();
        this.setRandomLife();
    }
    
    init() {
        let sizeRoll = random();
        if (sizeRoll > 0.95) this.baseRadius = random(35, 50); 
        else if (sizeRoll > 0.8) this.baseRadius = random(20, 35); 
        else if (sizeRoll > 0.4) this.baseRadius = random(10, 20); 
        else this.baseRadius = random(5, 12); 
        
        this.pos = createVector(
            random(PARTICLE_ZONE.x, PARTICLE_ZONE.x + PARTICLE_ZONE.w) * width,
            random(PARTICLE_ZONE.y, PARTICLE_ZONE.y + PARTICLE_ZONE.h) * height
        );
        this.origin = this.pos.copy();
        this.vel = createVector(0, 0);
        this.acc = createVector(0, 0);
        this.noiseOffset = random(1000);
        
        this.vertices = [];
        const numVertices = floor(random(8, 16));
        for(let i=0; i<numVertices; i++) {
            this.vertices.push(random(0.7, 1.3));
        }
        
        this.internalDots = [];
        const dotCount = floor(random(2, 6));
        for(let i=0; i<dotCount; i++) {
            this.internalDots.push({
                x: random(-0.4, 0.4),
                y: random(-0.4, 0.4),
                r: random(1, 3)
            });
        }
    }
    
    setRandomLife() {
        this.lifeSpan = random(400, 1200);
        this.age = random(0, this.lifeSpan);
        this.opacity = 0;
    }
    
    update(hVib, tVib, pPos, pVel, pInt) {
        this.age += 1;
        if (this.age > this.lifeSpan) {
            this.init();
            this.setRandomLife();
        }
        
        let fadeScale = sin((this.age / this.lifeSpan) * PI);
        this.opacity = fadeScale * 180;

        this.acc.set(0, 0);

        let n = noise(this.pos.x * 0.002, this.pos.y * 0.002, frameCount * 0.005);
        let angle = map(n, 0, 1, 0, TWO_PI);
        this.acc.add(p5.Vector.fromAngle(angle).mult(0.02));
        
        let px = pPos.x * width;
        let py = pPos.y * height;
        let distToPerson = dist(this.pos.x, this.pos.y, px, py);
        
        if (distToPerson < 500) {
            let repulsion = p5.Vector.sub(this.pos, createVector(px, py));
            repulsion.normalize();
            let trajectory = createVector(pVel.x * width, pVel.y * height);
            trajectory.normalize();
            
            let forceMag = map(distToPerson, 0, 500, 1.5, 0) * (pInt + 0.3);
            let finalForce = p5.Vector.add(
                p5.Vector.mult(repulsion, 0.6), 
                p5.Vector.mult(trajectory, 0.4)
            );
            this.acc.add(p5.Vector.mult(finalForce, forceMag));
        }
        
        let recovery = p5.Vector.sub(this.origin, this.pos);
        recovery.mult(0.0015);
        this.acc.add(recovery);
        
        let mass = map(this.baseRadius, 5, 50, 1.5, 0.5);
        this.vel.add(p5.Vector.mult(this.acc, mass));
        this.vel.limit(2.0 + hVib * 4);
        this.pos.add(this.vel);
        this.vel.mult(0.93);
        
        let left = PARTICLE_ZONE.x * width;
        let right = (PARTICLE_ZONE.x + PARTICLE_ZONE.w) * width;
        let top = PARTICLE_ZONE.y * height;
        let bottom = (PARTICLE_ZONE.y + PARTICLE_ZONE.h) * height;
        
        let r = this.baseRadius;
        if (this.pos.x < left + r) {
            this.pos.x = left + r;
            this.vel.x *= -0.3;
        } else if (this.pos.x > right - r) {
            this.pos.x = right - r;
            this.vel.x *= -0.3;
        }
        if (this.pos.y < top + r) {
            this.pos.y = top + r;
            this.vel.y *= -0.3;
        } else if (this.pos.y > bottom - r) {
            this.pos.y = bottom - r;
            this.vel.y *= -0.3;
        }
    }
    
    display() {
        if (this.opacity < 1) return;
        
        push();
        translate(this.pos.x, this.pos.y);
        
        strokeWeight(1.0);
        stroke(85, 107, 47, this.opacity);
        fill(120, 140, 80, this.opacity * 0.3);
        
        beginShape();
        for(let i=0; i<this.vertices.length; i++) {
            let angle = map(i, 0, this.vertices.length, 0, TWO_PI);
            let r = this.baseRadius * this.vertices[i] * (1 + 0.03 * sin(frameCount * 0.03 + this.noiseOffset));
            let x = cos(angle) * r;
            let y = sin(angle) * r;
            curveVertex(x, y);
        }
        for(let i=0; i<this.vertices.length; i++) {
            let angle = map(i, 0, this.vertices.length, 0, TWO_PI);
            let r = this.baseRadius * this.vertices[i] * (1 + 0.03 * sin(frameCount * 0.03 + this.noiseOffset));
            let x = cos(angle) * r;
            let y = sin(angle) * r;
            curveVertex(x, y);
        }
        endShape(CLOSE);
        
        noFill();
        stroke(85, 107, 47, this.opacity * 0.5);
        this.internalDots.forEach(dot => {
            let dx = dot.x * this.baseRadius;
            let dy = dot.y * this.baseRadius;
            ellipse(dx, dy, dot.r, dot.r);
        });
        
        pop();
    }
}

function windowResized() {
    resizeCanvas(windowWidth, windowHeight);
}
