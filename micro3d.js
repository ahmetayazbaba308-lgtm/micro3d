// Micro3D v7.1.0 - Copyright (c) 2026 ahmetayazbaba308-lgtm - MIT License
// micro3d.js - WebGL2 öncelikli, bağımsız 3D kütüphanesi (v7.1.0 - V7 Çekirdek Korumalı)
// V6/V7 özellikleri korunarak MeshPhysicalMaterial, PMREMGenerator, PointLight Shadows,
// Shape & ExtrudeGeometry, gelişmiş AnimationMixer harmanlama, Raycaster, Frustum Culling,
// InstancedMesh, Sprite ve Texture mipmap/sıkıştırma + roughnessMap/aoMap eklendi/güçlendirildi.

(function (global) {
    "use strict";

    const MAX_POINT_LIGHTS = 8;
    const MAX_DIR_LIGHTS = 4;
    const MAX_SPOT_LIGHTS = 4;
    const MAX_POINT_SHADOW_LIGHTS = 2;
    const MAX_BONES = 64;
    const MAX_MORPH_TARGETS = 4;

    const _scratchM1 = new Float32Array(16);
    const _scratchM2 = new Float32Array(16);
    const _scratchM3 = new Float32Array(16);

    const Vec3 = {
        create(x = 0, y = 0, z = 0) {
            return { x, y, z };
        },
        sub(a, b) {
            return { x: a.x - b.x, y: a.y - b.y, z: a.z - b.z };
        },
        add(a, b) {
            return { x: a.x + b.x, y: a.y + b.y, z: a.z + b.z };
        },
        scale(v, s) {
            return { x: v.x * s, y: v.y * s, z: v.z * s };
        },
        dot(a, b) {
            return a.x * b.x + a.y * b.y + a.z * b.z;
        },
        cross(a, b) {
            return {
                x: a.y * b.z - a.z * b.y,
                y: a.z * b.x - a.x * b.z,
                z: a.x * b.y - a.y * b.x
            };
        },
        length(v) {
            return Math.hypot(v.x, v.y, v.z);
        },
        lengthSq(v) {
            return v.x * v.x + v.y * v.y + v.z * v.z;
        },
        normalize(v) {
            const l = Math.hypot(v.x, v.y, v.z) || 1;
            return { x: v.x / l, y: v.y / l, z: v.z / l };
        },
        clamp(v, minV, maxV) {
            return {
                x: Math.max(minV.x, Math.min(maxV.x, v.x)),
                y: Math.max(minV.y, Math.min(maxV.y, v.y)),
                z: Math.max(minV.z, Math.min(maxV.z, v.z))
            };
        },
        lerp(a, b, t) {
            return {
                x: a.x + (b.x - a.x) * t,
                y: a.y + (b.y - a.y) * t,
                z: a.z + (b.z - a.z) * t
            };
        }
    };

    const Mat4 = {
        identity(out = null) {
            const m = out || new Float32Array(16);
            m[0] = 1; m[1] = 0; m[2] = 0; m[3] = 0;
            m[4] = 0; m[5] = 1; m[6] = 0; m[7] = 0;
            m[8] = 0; m[9] = 0; m[10] = 1; m[11] = 0;
            m[12] = 0; m[13] = 0; m[14] = 0; m[15] = 1;
            return m;
        },

        copy(out, a) {
            out.set(a);
            return out;
        },

        perspective(fovRad, aspect, near, far, out = null) {
            const m = out || new Float32Array(16);
            const f = 1.0 / Math.tan(fovRad / 2);
            const nf = 1 / (near - far);
            m.fill(0);
            m[0] = f / aspect;
            m[5] = f;
            m[10] = (far + near) * nf;
            m[11] = -1;
            m[14] = 2 * far * near * nf;
            return m;
        },

        ortho(left, right, bottom, top, near, far, out = null) {
            const m = out || new Float32Array(16);
            const lr = 1 / (left - right);
            const bt = 1 / (bottom - top);
            const nf = 1 / (near - far);
            m.fill(0);
            m[0] = -2 * lr;
            m[5] = -2 * bt;
            m[10] = 2 * nf;
            m[12] = (left + right) * lr;
            m[13] = (top + bottom) * bt;
            m[14] = (far + near) * nf;
            m[15] = 1;
            return m;
        },

        lookAt(eye, target, up = { x: 0, y: 1, z: 0 }, out = null) {
            const m = out || new Float32Array(16);
            const zAxis = Vec3.normalize(Vec3.sub(eye, target));
            const xAxis = Vec3.normalize(Vec3.cross(up, zAxis));
            const yAxis = Vec3.cross(zAxis, xAxis);

            m[0] = xAxis.x; m[1] = yAxis.x; m[2] = zAxis.x; m[3] = 0;
            m[4] = xAxis.y; m[5] = yAxis.y; m[6] = zAxis.y; m[7] = 0;
            m[8] = xAxis.z; m[9] = yAxis.z; m[10] = zAxis.z; m[11] = 0;
            m[12] = -Vec3.dot(xAxis, eye);
            m[13] = -Vec3.dot(yAxis, eye);
            m[14] = -Vec3.dot(zAxis, eye);
            m[15] = 1;
            return m;
        },

        multiplyInto(out, a, b) {
            const a00 = a[0], a01 = a[1], a02 = a[2], a03 = a[3];
            const a10 = a[4], a11 = a[5], a12 = a[6], a13 = a[7];
            const a20 = a[8], a21 = a[9], a22 = a[10], a23 = a[11];
            const a30 = a[12], a31 = a[13], a32 = a[14], a33 = a[15];

            for (let col = 0; col < 4; col++) {
                const b0 = b[col * 4];
                const b1 = b[col * 4 + 1];
                const b2 = b[col * 4 + 2];
                const b3 = b[col * 4 + 3];
                const o = col * 4;
                out[o]     = a00 * b0 + a10 * b1 + a20 * b2 + a30 * b3;
                out[o + 1] = a01 * b0 + a11 * b1 + a21 * b2 + a31 * b3;
                out[o + 2] = a02 * b0 + a12 * b1 + a22 * b2 + a32 * b3;
                out[o + 3] = a03 * b0 + a13 * b1 + a23 * b2 + a33 * b3;
            }
            return out;
        },

        multiply(a, b) {
            return this.multiplyInto(new Float32Array(16), a, b);
        },

        translation(x, y, z, out = null) {
            const m = this.identity(out);
            m[12] = x; m[13] = y; m[14] = z;
            return m;
        },

        scaling(sx, sy, sz, out = null) {
            const m = out || new Float32Array(16);
            m.fill(0);
            m[0] = sx; m[5] = sy; m[10] = sz; m[15] = 1;
            return m;
        },

        rotationX(rad, out = null) {
            const m = this.identity(out);
            const c = Math.cos(rad), s = Math.sin(rad);
            m[5] = c; m[6] = s; m[9] = -s; m[10] = c;
            return m;
        },

        rotationY(rad, out = null) {
            const m = this.identity(out);
            const c = Math.cos(rad), s = Math.sin(rad);
            m[0] = c; m[2] = -s; m[8] = s; m[10] = c;
            return m;
        },

        rotationZ(rad, out = null) {
            const m = this.identity(out);
            const c = Math.cos(rad), s = Math.sin(rad);
            m[0] = c; m[1] = s; m[4] = -s; m[5] = c;
            return m;
        },

        fromQuat(q, out = null) {
            const m = out || new Float32Array(16);
            const arr = (q && typeof q.toArray === "function") ? q.toArray() : q;
            const x = (arr && arr[0]) || 0;
            const y = (arr && arr[1]) || 0;
            const z = (arr && arr[2]) || 0;
            const w = (arr && arr[3] !== undefined) ? arr[3] : 1;
            const x2 = x + x, y2 = y + y, z2 = z + z;
            const xx = x * x2, xy = x * y2, xz = x * z2;
            const yy = y * y2, yz = y * z2, zz = z * z2;
            const wx = w * x2, wy = w * y2, wz = w * z2;

            m[0] = 1 - (yy + zz); m[1] = xy + wz;       m[2] = xz - wy;       m[3] = 0;
            m[4] = xy - wz;       m[5] = 1 - (xx + zz); m[6] = yz + wx;       m[7] = 0;
            m[8] = xz + wy;       m[9] = yz - wx;       m[10] = 1 - (xx + yy); m[11] = 0;
            m[12] = 0;            m[13] = 0;            m[14] = 0;            m[15] = 1;
            return m;
        },

        composeInto(out, pos, rot, scale, quat = null) {
            const t = this.translation(pos.x || 0, pos.y || 0, pos.z || 0, _scratchM1);
            let rMat;
            if (quat && ((Array.isArray(quat) && quat.length === 4) || (typeof quat === "object" && "x" in quat && "w" in quat))) {
                rMat = this.fromQuat(quat, _scratchM2);
            } else {
                const rx = this.rotationX(rot.x || 0, _scratchM2);
                const ry = this.rotationY(rot.y || 0, _scratchM3);
                const rxy = this.multiply(ry, rx);
                const rz = this.rotationZ(rot.z || 0, _scratchM2);
                rMat = this.multiplyInto(_scratchM2, rz, rxy);
            }
            const tr = this.multiplyInto(_scratchM3, t, rMat);
            const s = this.scaling(
                scale.x !== undefined ? scale.x : 1,
                scale.y !== undefined ? scale.y : 1,
                scale.z !== undefined ? scale.z : 1,
                _scratchM1
            );
            return this.multiplyInto(out, tr, s);
        },

        compose(pos, rot, scale, quat = null) {
            return this.composeInto(new Float32Array(16), pos, rot, scale, quat);
        },

        invertInto(out, m) {
            const inv = out || new Float32Array(16);
            inv[0] = m[5] * m[10] * m[15] - m[5] * m[11] * m[14] - m[9] * m[6] * m[15] + m[9] * m[7] * m[14] + m[13] * m[6] * m[11] - m[13] * m[7] * m[10];
            inv[4] = -m[4] * m[10] * m[15] + m[4] * m[11] * m[14] + m[8] * m[6] * m[15] - m[8] * m[7] * m[14] - m[12] * m[6] * m[11] + m[12] * m[7] * m[10];
            inv[8] = m[4] * m[9] * m[15] - m[4] * m[11] * m[13] - m[8] * m[5] * m[15] + m[8] * m[7] * m[13] + m[12] * m[5] * m[11] - m[12] * m[7] * m[9];
            inv[12] = -m[4] * m[9] * m[14] + m[4] * m[10] * m[13] + m[8] * m[5] * m[14] - m[8] * m[6] * m[13] - m[12] * m[5] * m[10] + m[12] * m[6] * m[9];

            inv[1] = -m[1] * m[10] * m[15] + m[1] * m[11] * m[14] + m[9] * m[2] * m[15] - m[9] * m[3] * m[14] - m[13] * m[2] * m[11] + m[13] * m[3] * m[10];
            inv[5] = m[0] * m[10] * m[15] - m[0] * m[11] * m[14] - m[8] * m[2] * m[15] + m[8] * m[3] * m[14] + m[12] * m[2] * m[11] - m[12] * m[3] * m[10];
            inv[9] = -m[0] * m[9] * m[15] + m[0] * m[11] * m[13] + m[8] * m[1] * m[15] - m[8] * m[3] * m[13] - m[12] * m[1] * m[11] + m[12] * m[3] * m[9];
            inv[13] = m[0] * m[9] * m[14] - m[0] * m[10] * m[13] - m[8] * m[1] * m[14] + m[8] * m[2] * m[13] + m[12] * m[1] * m[10] - m[12] * m[2] * m[9];

            inv[2] = m[1] * m[6] * m[15] - m[1] * m[7] * m[14] - m[5] * m[2] * m[15] + m[5] * m[3] * m[14] + m[13] * m[2] * m[7] - m[13] * m[3] * m[6];
            inv[6] = -m[0] * m[6] * m[15] + m[0] * m[7] * m[14] + m[4] * m[2] * m[15] - m[4] * m[3] * m[14] - m[12] * m[2] * m[7] + m[12] * m[3] * m[6];
            inv[10] = m[0] * m[5] * m[15] - m[0] * m[7] * m[13] - m[4] * m[1] * m[15] + m[4] * m[3] * m[13] + m[12] * m[1] * m[7] - m[12] * m[3] * m[5];
            inv[14] = -m[0] * m[5] * m[14] + m[0] * m[6] * m[13] + m[4] * m[1] * m[14] - m[4] * m[2] * m[13] - m[12] * m[1] * m[6] + m[12] * m[2] * m[5];

            inv[3] = -m[1] * m[6] * m[11] + m[1] * m[7] * m[10] + m[5] * m[2] * m[11] - m[5] * m[3] * m[10] - m[9] * m[2] * m[7] + m[9] * m[3] * m[6];
            inv[7] = m[0] * m[6] * m[11] - m[0] * m[7] * m[10] - m[4] * m[2] * m[11] + m[4] * m[3] * m[10] + m[8] * m[2] * m[7] - m[8] * m[3] * m[6];
            inv[11] = -m[0] * m[5] * m[11] + m[0] * m[7] * m[9] + m[4] * m[1] * m[11] - m[4] * m[3] * m[9] - m[8] * m[1] * m[7] + m[8] * m[3] * m[5];
            inv[15] = m[0] * m[5] * m[10] - m[0] * m[6] * m[9] - m[4] * m[1] * m[10] + m[4] * m[2] * m[9] + m[8] * m[1] * m[6] - m[8] * m[2] * m[5];

            let det = m[0] * inv[0] + m[1] * inv[4] + m[2] * inv[8] + m[3] * inv[12];
            if (Math.abs(det) < 1e-8) return this.identity(inv);
            det = 1.0 / det;
            for (let i = 0; i < 16; i++) inv[i] *= det;
            return inv;
        },

        invert(m) {
            return this.invertInto(new Float32Array(16), m);
        },

        transposeInto(out, m) {
            const t = out || new Float32Array(16);
            t[0] = m[0]; t[1] = m[4]; t[2] = m[8];  t[3] = m[12];
            t[4] = m[1]; t[5] = m[5]; t[6] = m[9];  t[7] = m[13];
            t[8] = m[2]; t[9] = m[6]; t[10] = m[10]; t[11] = m[14];
            t[12] = m[3]; t[13] = m[7]; t[14] = m[11]; t[15] = m[15];
            return t;
        },

        transpose(m) {
            return this.transposeInto(new Float32Array(16), m);
        },

        normalMatrixInto(out, model) {
            this.invertInto(_scratchM3, model);
            return this.transposeInto(out, _scratchM3);
        },

        normalMatrix(model) {
            return this.normalMatrixInto(new Float32Array(16), model);
        },

        transformPoint(m, x, y, z) {
            const w = m[3] * x + m[7] * y + m[11] * z + m[15] || 1;
            return {
                x: (m[0] * x + m[4] * y + m[8] * z + m[12]) / w,
                y: (m[1] * x + m[5] * y + m[9] * z + m[13]) / w,
                z: (m[2] * x + m[6] * y + m[10] * z + m[14]) / w
            };
        },

        transformNormal(m, nx, ny, nz) {
            const x = m[0] * nx + m[4] * ny + m[8] * nz;
            const y = m[1] * nx + m[5] * ny + m[9] * nz;
            const z = m[2] * nx + m[6] * ny + m[10] * nz;
            const len = Math.hypot(x, y, z) || 1;
            return { x: x / len, y: y / len, z: z / len };
        }
    };

    // ==========================================
    // QUATERNION CLASS
    // ==========================================
    class Quaternion {
        constructor(x = 0, y = 0, z = 0, w = 1) {
            this.x = x;
            this.y = y;
            this.z = z;
            this.w = w;
        }

        clone() {
            return new Quaternion(this.x, this.y, this.z, this.w);
        }

        copy(q) {
            this.x = q.x; this.y = q.y; this.z = q.z; this.w = q.w;
            return this;
        }

        toArray() {
            return [this.x, this.y, this.z, this.w];
        }

        normalize() {
            const len = Math.hypot(this.x, this.y, this.z, this.w) || 1;
            this.x /= len; this.y /= len; this.z /= len; this.w /= len;
            return this;
        }

        setFromAxisAngle(axis, angleRad) {
            const n = Vec3.normalize(axis);
            const half = angleRad * 0.5;
            const s = Math.sin(half);
            this.x = n.x * s;
            this.y = n.y * s;
            this.z = n.z * s;
            this.w = Math.cos(half);
            return this;
        }

        setFromEuler(x, y, z) {
            const c1 = Math.cos(x * 0.5), s1 = Math.sin(x * 0.5);
            const c2 = Math.cos(y * 0.5), s2 = Math.sin(y * 0.5);
            const c3 = Math.cos(z * 0.5), s3 = Math.sin(z * 0.5);
            this.x = s1 * c2 * c3 + c1 * s2 * s3;
            this.y = c1 * s2 * c3 - s1 * c2 * s3;
            this.z = c1 * c2 * s3 + s1 * s2 * c3;
            this.w = c1 * c2 * c3 - s1 * s2 * s3;
            return this.normalize();
        }

        multiply(q) {
            const ax = this.x, ay = this.y, az = this.z, aw = this.w;
            const bx = q.x, by = q.y, bz = q.z, bw = q.w;
            this.x = aw * bx + ax * bw + ay * bz - az * by;
            this.y = aw * by - ax * bz + ay * bw + az * bx;
            this.z = aw * bz + ax * by - ay * bx + az * bw;
            this.w = aw * bw - ax * bx - ay * by - az * bz;
            return this;
        }

        slerp(qb, t) {
            const res = slerpQuat([this.x, this.y, this.z, this.w], qb.toArray ? qb.toArray() : qb, t);
            this.x = res[0]; this.y = res[1]; this.z = res[2]; this.w = res[3];
            return this;
        }

        toMat4(out = null) {
            return Mat4.fromQuat([this.x, this.y, this.z, this.w], out);
        }
    }

    function slerpQuat(q0, q1, t) {
        const aArr = (q0 && typeof q0.toArray === "function") ? q0.toArray() : q0;
        const bArr = (q1 && typeof q1.toArray === "function") ? q1.toArray() : q1;
        let ax = aArr[0] || 0, ay = aArr[1] || 0, az = aArr[2] || 0, aw = aArr[3] !== undefined ? aArr[3] : 1;
        let bx = bArr[0] || 0, by = bArr[1] || 0, bz = bArr[2] || 0, bw = bArr[3] !== undefined ? bArr[3] : 1;

        let dot = ax * bx + ay * by + az * bz + aw * bw;
        if (dot < 0) {
            dot = -dot;
            bx = -bx; by = -by; bz = -bz; bw = -bw;
        }
        if (dot > 0.9995) {
            const x = ax + (bx - ax) * t;
            const y = ay + (by - ay) * t;
            const z = az + (bz - az) * t;
            const w = aw + (bw - aw) * t;
            const len = Math.hypot(x, y, z, w) || 1;
            return [x / len, y / len, z / len, w / len];
        }
        const theta0 = Math.acos(Math.max(-1, Math.min(1, dot)));
        const sinTheta0 = Math.sin(theta0);
        const theta = theta0 * t;
        const sinTheta = Math.sin(theta);
        const s0 = Math.cos(theta) - dot * sinTheta / sinTheta0;
        const s1 = sinTheta / sinTheta0;
        return [
            ax * s0 + bx * s1,
            ay * s0 + by * s1,
            az * s0 + bz * s1,
            aw * s0 + bw * s1
        ];
    }

    // ==========================================
    // CURVE / SPLINE SYSTEM (CATMULL-ROM)
    // ==========================================
    class CatmullRomCurve3 {
        constructor(points = [], closed = false, tension = 0.5) {
            this.points = points.map((p) => ({ x: p.x || 0, y: p.y || 0, z: p.z || 0 }));
            this.closed = !!closed;
            this.tension = tension;
        }

        _catmullRom(p0, p1, p2, p3, t, tension) {
            const t2 = t * t;
            const t3 = t2 * t;
            const s = (1 - tension) * 0.5;
            const c0 = -s * t3 + 2 * s * t2 - s * t;
            const c1 = (2 - s) * t3 + (s - 3) * t2 + 1;
            const c2 = (s - 2) * t3 + (3 - 2 * s) * t2 + s * t;
            const c3 = s * t3 - s * t2;
            return {
                x: p0.x * c0 + p1.x * c1 + p2.x * c2 + p3.x * c3,
                y: p0.y * c0 + p1.y * c1 + p2.y * c2 + p3.y * c3,
                z: p0.z * c0 + p1.z * c1 + p2.z * c2 + p3.z * c3
            };
        }

        getPointAt(u) {
            const pts = this.points;
            if (pts.length === 0) return { x: 0, y: 0, z: 0 };
            if (pts.length === 1) return { ...pts[0] };

            const clamped = this.closed ? (((u % 1) + 1) % 1) : Math.max(0, Math.min(1, u));
            const segCount = this.closed ? pts.length : pts.length - 1;
            const scaled = clamped * segCount;
            const idx = Math.min(segCount - 1, Math.floor(scaled));
            const localT = scaled - idx;

            const getPt = (i) => {
                if (this.closed) {
                    const wrapped = ((i % pts.length) + pts.length) % pts.length;
                    return pts[wrapped];
                }
                return pts[Math.max(0, Math.min(pts.length - 1, i))];
            };

            return this._catmullRom(getPt(idx - 1), getPt(idx), getPt(idx + 1), getPt(idx + 2), localT, this.tension);
        }

        getTangentAt(u) {
            const eps = 0.002;
            const pA = this.getPointAt(Math.max(0, u - eps));
            const pB = this.getPointAt(Math.min(1, u + eps));
            return Vec3.normalize(Vec3.sub(pB, pA));
        }

        getSpacedPoints(divisions = 32) {
            const steps = Math.max(1, divisions);
            const out = [];
            for (let i = 0; i <= steps; i++) {
                out.push(this.getPointAt(i / steps));
            }
            return out;
        }
    }

    // ==========================================
    // 2D SHAPE & EXTRUDE HELPERS
    // ==========================================
    class Shape {
        constructor(points = []) {
            this.curves = [];
            this.holes = [];
            this.currentPoint = { x: 0, y: 0 };
            if (Array.isArray(points) && points.length > 0) {
                this.moveTo(points[0].x || 0, points[0].y || 0);
                for (let i = 1; i < points.length; i++) {
                    this.lineTo(points[i].x || 0, points[i].y || 0);
                }
            }
        }

        moveTo(x, y) {
            this.currentPoint = { x, y };
            return this;
        }

        lineTo(x, y) {
            const p0 = { ...this.currentPoint };
            const p1 = { x, y };
            this.curves.push({ type: "line", p0, p1 });
            this.currentPoint = p1;
            return this;
        }

        quadraticCurveTo(cpx, cpy, x, y) {
            const p0 = { ...this.currentPoint };
            const cp = { x: cpx, y: cpy };
            const p1 = { x, y };
            this.curves.push({ type: "quad", p0, cp, p1 });
            this.currentPoint = p1;
            return this;
        }

        bezierCurveTo(cp1x, cp1y, cp2x, cp2y, x, y) {
            const p0 = { ...this.currentPoint };
            const cp1 = { x: cp1x, y: cp1y };
            const cp2 = { x: cp2x, y: cp2y };
            const p1 = { x, y };
            this.curves.push({ type: "cubic", p0, cp1, cp2, p1 });
            this.currentPoint = p1;
            return this;
        }

        absarc(cx, cy, radius, startAngle, endAngle, clockwise = false) {
            const steps = 20;
            const pts = [];
            for (let i = 0; i <= steps; i++) {
                const t = i / steps;
                const ang = clockwise
                    ? startAngle - (startAngle - endAngle) * t
                    : startAngle + (endAngle - startAngle) * t;
                pts.push({ x: cx + Math.cos(ang) * radius, y: cy + Math.sin(ang) * radius });
            }
            if (pts.length > 0) {
                this.curves.push({ type: "poly", pts });
                this.currentPoint = { ...pts[pts.length - 1] };
            }
            return this;
        }

        addHole(holeShapeOrPoints) {
            if (holeShapeOrPoints instanceof Shape) {
                this.holes.push(holeShapeOrPoints);
            } else if (Array.isArray(holeShapeOrPoints)) {
                this.holes.push(new Shape(holeShapeOrPoints));
            }
            return this;
        }

        getPoints(curveSegments = 12) {
            const segs = Math.max(2, curveSegments);
            const pts = [];
            const pushUnique = (p) => {
                const prev = pts[pts.length - 1];
                if (!prev || Math.hypot(prev.x - p.x, prev.y - p.y) > 1e-5) {
                    pts.push({ x: p.x, y: p.y });
                }
            };

            for (const c of this.curves) {
                if (c.type === "line") {
                    pushUnique(c.p0);
                    pushUnique(c.p1);
                } else if (c.type === "poly") {
                    for (const p of c.pts) pushUnique(p);
                } else if (c.type === "quad") {
                    for (let i = 0; i <= segs; i++) {
                        const t = i / segs;
                        const u = 1 - t;
                        pushUnique({
                            x: u * u * c.p0.x + 2 * u * t * c.cp.x + t * t * c.p1.x,
                            y: u * u * c.p0.y + 2 * u * t * c.cp.y + t * t * c.p1.y
                        });
                    }
                } else if (c.type === "cubic") {
                    for (let i = 0; i <= segs; i++) {
                        const t = i / segs;
                        const u = 1 - t;
                        const b0 = u * u * u;
                        const b1 = 3 * u * u * t;
                        const b2 = 3 * u * t * t;
                        const b3 = t * t * t;
                        pushUnique({
                            x: b0 * c.p0.x + b1 * c.cp1.x + b2 * c.cp2.x + b3 * c.p1.x,
                            y: b0 * c.p0.y + b1 * c.cp1.y + b2 * c.cp2.y + b3 * c.p1.y
                        });
                    }
                }
            }
            if (pts.length > 2) {
                const first = pts[0], last = pts[pts.length - 1];
                if (Math.hypot(first.x - last.x, first.y - last.y) < 1e-4) {
                    pts.pop();
                }
            }
            return pts;
        }
    }

    function _polygonArea2D(pts) {
        let area = 0;
        for (let i = 0; i < pts.length; i++) {
            const a = pts[i], b = pts[(i + 1) % pts.length];
            area += (a.x * b.y - b.x * a.y);
        }
        return area * 0.5;
    }

    function _pointInTriangle2D(p, a, b, c) {
        const d1 = (p.x - b.x) * (a.y - b.y) - (a.x - b.x) * (p.y - b.y);
        const d2 = (p.x - c.x) * (b.y - c.y) - (b.x - c.x) * (p.y - c.y);
        const d3 = (p.x - a.x) * (c.y - a.y) - (c.x - a.x) * (p.y - a.y);
        const hasNeg = (d1 < 0) || (d2 < 0) || (d3 < 0);
        const hasPos = (d1 > 0) || (d2 > 0) || (d3 > 0);
        return !(hasNeg && hasPos);
    }

    function _triangulatePolygon2D(rawPts) {
        const pts = rawPts.map((p) => ({ x: p.x, y: p.y }));
        if (pts.length < 3) return [];
        if (_polygonArea2D(pts) < 0) pts.reverse();

        const remaining = pts.map((_, idx) => idx);
        const tris = [];
        let guard = 0;

        while (remaining.length > 3 && guard < 2000) {
            guard++;
            let earFound = false;
            const n = remaining.length;

            for (let i = 0; i < n; i++) {
                const prevIdx = remaining[(i + n - 1) % n];
                const currIdx = remaining[i];
                const nextIdx = remaining[(i + 1) % n];

                const a = pts[prevIdx], b = pts[currIdx], c = pts[nextIdx];
                const cross = (b.x - a.x) * (c.y - a.y) - (b.y - a.y) * (c.x - a.x);
                if (cross <= 1e-7) continue;

                let hasInside = false;
                for (let j = 0; j < n; j++) {
                    const testIdx = remaining[j];
                    if (testIdx === prevIdx || testIdx === currIdx || testIdx === nextIdx) continue;
                    if (_pointInTriangle2D(pts[testIdx], a, b, c)) {
                        hasInside = true;
                        break;
                    }
                }
                if (hasInside) continue;

                tris.push([a, b, c]);
                remaining.splice(i, 1);
                earFound = true;
                break;
            }

            if (!earFound) break;
        }

        if (remaining.length === 3) {
            tris.push([pts[remaining[0]], pts[remaining[1]], pts[remaining[2]]]);
        }
        return tris;
    }

    function _mergeShapeWithHoles(outerPts, holesPtsList) {
        let poly = outerPts.map((p) => ({ x: p.x, y: p.y }));
        if (_polygonArea2D(poly) < 0) poly.reverse();

        for (const hRaw of holesPtsList || []) {
            if (!hRaw || hRaw.length < 3) continue;
            let hole = hRaw.map((p) => ({ x: p.x, y: p.y }));
            if (_polygonArea2D(hole) > 0) hole.reverse();

            let rightIdx = 0;
            for (let i = 1; i < hole.length; i++) {
                if (hole[i].x > hole[rightIdx].x) rightIdx = i;
            }
            const hp = hole[rightIdx];

            let bestPolyIdx = 0;
            let bestDist = Infinity;
            for (let i = 0; i < poly.length; i++) {
                const d = Math.hypot(poly[i].x - hp.x, poly[i].y - hp.y);
                if (d < bestDist) {
                    bestDist = d;
                    bestPolyIdx = i;
                }
            }

            const rotatedHole = [];
            for (let i = 0; i < hole.length; i++) {
                rotatedHole.push(hole[(rightIdx + i) % hole.length]);
            }
            rotatedHole.push({ ...hole[rightIdx] });

            const nextPoly = [];
            for (let i = 0; i <= bestPolyIdx; i++) nextPoly.push(poly[i]);
            for (const rp of rotatedHole) nextPoly.push(rp);
            nextPoly.push({ ...poly[bestPolyIdx] });
            for (let i = bestPolyIdx + 1; i < poly.length; i++) nextPoly.push(poly[i]);
            poly = nextPoly;
        }
        return poly;
    }

    function computeTriangleNormal(ax, ay, az, bx, by, bz, cx, cy, cz) {
        const ux = bx - ax, uy = by - ay, uz = bz - az;
        const vx = cx - ax, vy = cy - ay, vz = cz - az;
        const nx = uy * vz - uz * vy;
        const ny = uz * vx - ux * vz;
        const nz = ux * vy - uy * vx;
        const len = Math.hypot(nx, ny, nz) || 1;
        return [nx / len, ny / len, nz / len];
    }

    function expandColorArray(color, vertexCount) {
        const rgba = Array.isArray(color) && color.length >= 3
            ? [color[0], color[1], color[2], color[3] !== undefined ? color[3] : 1.0]
            : [0.85, 0.88, 0.95, 1.0];
        const out = new Array(vertexCount * 4);
        for (let i = 0; i < vertexCount; i++) {
            out[i * 4] = rgba[0];
            out[i * 4 + 1] = rgba[1];
            out[i * 4 + 2] = rgba[2];
            out[i * 4 + 3] = rgba[3];
        }
        return out;
    }

    function expandNormalsFromPositions(positions) {
        const normals = [];
        for (let i = 0; i < positions.length; i += 9) {
            const n = computeTriangleNormal(
                positions[i], positions[i + 1], positions[i + 2],
                positions[i + 3], positions[i + 4], positions[i + 5],
                positions[i + 6], positions[i + 7], positions[i + 8]
            );
            for (let v = 0; v < 3; v++) normals.push(n[0], n[1], n[2]);
        }
        return normals;
    }

    function generateAutoUVs(positions, normals) {
        const uvs = [];
        for (let i = 0; i < positions.length; i += 3) {
            const x = positions[i], y = positions[i + 1], z = positions[i + 2];
            const nx = Math.abs(normals[i] || 0);
            const ny = Math.abs(normals[i + 1] || 0);
            const nz = Math.abs(normals[i + 2] || 0);
            if (ny >= nx && ny >= nz) uvs.push(x * 0.5 + 0.5, z * 0.5 + 0.5);
            else if (nx >= ny && nx >= nz) uvs.push(z * 0.5 + 0.5, y * 0.5 + 0.5);
            else uvs.push(x * 0.5 + 0.5, y * 0.5 + 0.5);
        }
        return uvs;
    }

    function computeTangents(positions, normals, uvs) {
        const tangents = new Array(positions.length).fill(0);
        for (let i = 0; i < positions.length; i += 9) {
            const uvIdx = (i / 3) * 2;
            const p0 = { x: positions[i], y: positions[i + 1], z: positions[i + 2] };
            const p1 = { x: positions[i + 3], y: positions[i + 4], z: positions[i + 5] };
            const p2 = { x: positions[i + 6], y: positions[i + 7], z: positions[i + 8] };

            const uv0 = { x: uvs[uvIdx] || 0, y: uvs[uvIdx + 1] || 0 };
            const uv1 = { x: uvs[uvIdx + 2] || 0, y: uvs[uvIdx + 3] || 0 };
            const uv2 = { x: uvs[uvIdx + 4] || 0, y: uvs[uvIdx + 5] || 0 };

            const dp1 = Vec3.sub(p1, p0);
            const dp2 = Vec3.sub(p2, p0);
            const duv1 = { x: uv1.x - uv0.x, y: uv1.y - uv0.y };
            const duv2 = { x: uv2.x - uv0.x, y: uv2.y - uv0.y };

            const denom = duv1.x * duv2.y - duv2.x * duv1.y;
            const r = Math.abs(denom) > 1e-6 ? 1.0 / denom : 1.0;

            let tan = {
                x: (dp1.x * duv2.y - dp2.x * duv1.y) * r,
                y: (dp1.y * duv2.y - dp2.y * duv1.y) * r,
                z: (dp1.z * duv2.y - dp2.z * duv1.y) * r
            };

            const n = { x: normals[i], y: normals[i + 1], z: normals[i + 2] };
            tan = Vec3.normalize(Vec3.sub(tan, Vec3.scale(n, Vec3.dot(n, tan))));

            for (let v = 0; v < 3; v++) {
                tangents[i + v * 3] = tan.x;
                tangents[i + v * 3 + 1] = tan.y;
                tangents[i + v * 3 + 2] = tan.z;
            }
        }
        return tangents;
    }

    // ==========================================
    // FRUSTUM CULLING
    // ==========================================
    class Frustum {
        constructor() {
            this.planes = [
                [0, 0, 0, 0], [0, 0, 0, 0],
                [0, 0, 0, 0], [0, 0, 0, 0],
                [0, 0, 0, 0], [0, 0, 0, 0]
            ];
        }

        setFromMatrix(m) {
            const setPlane = (idx, a, b, c, d) => {
                const len = Math.hypot(a, b, c) || 1;
                this.planes[idx][0] = a / len;
                this.planes[idx][1] = b / len;
                this.planes[idx][2] = c / len;
                this.planes[idx][3] = d / len;
            };

            setPlane(0, m[3] + m[0], m[7] + m[4], m[11] + m[8],  m[15] + m[12]);
            setPlane(1, m[3] - m[0], m[7] - m[4], m[11] - m[8],  m[15] - m[12]);
            setPlane(2, m[3] + m[1], m[7] + m[5], m[11] + m[9],  m[15] + m[13]);
            setPlane(3, m[3] - m[1], m[7] - m[5], m[11] - m[9],  m[15] - m[13]);
            setPlane(4, m[3] + m[2], m[7] + m[6], m[11] + m[10], m[15] + m[14]);
            setPlane(5, m[3] - m[2], m[7] - m[6], m[11] - m[10], m[15] - m[14]);
            return this;
        }

        intersectsSphere(center, radius) {
            const cx = center.x || 0, cy = center.y || 0, cz = center.z || 0;
            for (let i = 0; i < 6; i++) {
                const p = this.planes[i];
                const dist = p[0] * cx + p[1] * cy + p[2] * cz + p[3];
                if (dist < -radius) return false;
            }
            return true;
        }
    }

    // ==========================================
    // SCENE GRAPH BASE (OBJECT3D, GROUP & LOD)
    // ==========================================
    class Object3D {
        constructor(options = {}) {
            this.name = options.name || "Object3D";
            this.position = Object.assign({ x: 0, y: 0, z: 0 }, options.position);
            this.rotation = Object.assign({ x: 0, y: 0, z: 0 }, options.rotation);
            this.quaternion = options.quaternion
                ? (typeof options.quaternion.toArray === "function" ? options.quaternion.toArray() : [...options.quaternion])
                : null;
            this.scale = Object.assign({ x: 1, y: 1, z: 1 }, options.scale);
            this.parent = null;
            this.children = [];
            this.localMatrix = Mat4.identity();
            this.worldMatrix = Mat4.identity();
            this.visible = options.visible !== undefined ? options.visible : true;
            this.userData = options.userData || {};
        }

        add(child) {
            if (!child || child === this) return this;
            if (child.parent && child.parent !== this) {
                child.parent.remove(child);
            }
            child.parent = this;
            if (!this.children.includes(child)) {
                this.children.push(child);
            }
            return this;
        }

        remove(child) {
            if (!child) return this;
            this.children = this.children.filter((c) => c !== child);
            if (child.parent === this) child.parent = null;
            return this;
        }

        setPosition(x, y, z) {
            this.position.x = x; this.position.y = y; this.position.z = z;
            return this;
        }

        setRotation(x, y, z) {
            this.quaternion = null;
            this.rotation.x = x; this.rotation.y = y; this.rotation.z = z;
            return this;
        }

        setScale(x, y = x, z = x) {
            this.scale.x = x; this.scale.y = y; this.scale.z = z;
            return this;
        }

        lookAt(target) {
            this.quaternion = null;
            const wp = this.getWorldPosition();
            const dx = (target.x || 0) - wp.x;
            const dy = (target.y || 0) - wp.y;
            const dz = (target.z || 0) - wp.z;
            this.rotation.y = Math.atan2(dx, dz);
            const horiz = Math.hypot(dx, dz) || 1e-5;
            this.rotation.x = -Math.atan2(dy, horiz);
            return this;
        }

        getWorldPosition() {
            return {
                x: this.worldMatrix[12],
                y: this.worldMatrix[13],
                z: this.worldMatrix[14]
            };
        }

        updateMatrixWorld(force = false) {
            Mat4.composeInto(this.localMatrix, this.position, this.rotation, this.scale, this.quaternion);
            if (this.parent && this.parent.worldMatrix) {
                Mat4.multiplyInto(this.worldMatrix, this.parent.worldMatrix, this.localMatrix);
            } else {
                Mat4.copy(this.worldMatrix, this.localMatrix);
            }
            for (let i = 0; i < this.children.length; i++) {
                this.children[i].updateMatrixWorld(force);
            }
        }

        getModelMatrix() {
            return this.worldMatrix;
        }

        traverse(fn) {
            fn(this);
            for (let i = 0; i < this.children.length; i++) {
                this.children[i].traverse(fn);
            }
        }
    }

    class Group extends Object3D {
        constructor(options = {}) {
            super(Object.assign({ name: "Group" }, options));
            this.isGroup = true;
        }
    }

    class LOD extends Object3D {
        constructor(options = {}) {
            super(Object.assign({ name: "LOD" }, options));
            this.isLOD = true;
            this.levels = [];
        }

        addLevel(object, distance = 0) {
            if (!object) return this;
            this.levels.push({ object, distance });
            this.levels.sort((a, b) => a.distance - b.distance);
            this.add(object);
            return this;
        }

        update(camera) {
            if (!camera || !camera.position || this.levels.length === 0) return;
            const wp = this.getWorldPosition();
            const dist = Vec3.length(Vec3.sub(wp, camera.position));
            let activeIdx = 0;
            for (let i = 0; i < this.levels.length; i++) {
                if (dist >= this.levels[i].distance) activeIdx = i;
            }
            for (let i = 0; i < this.levels.length; i++) {
                this.levels[i].object.visible = (i === activeIdx);
            }
        }
    }

    // ==========================================
    // RENDER TARGET, TEXTURE, COMPRESSED TEXTURE, CUBE TEXTURE, PMREM & SKYBOX
    // ==========================================
    class WebGLRenderTarget {
        constructor(width = 512, height = 512, options = {}) {
            this.width = Math.max(1, width);
            this.height = Math.max(1, height);
            this.options = options;
            this.fb = null;
            this.texture = null;
            this.depthRB = null;
            this._gl = null;
        }

        ensure(gl) {
            if (this._gl === gl && this.fb) return this;
            this.dispose();
            this._gl = gl;

            this.fb = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, this.fb);

            this.texture = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this.texture);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, this.width, this.height, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

            this.depthRB = gl.createRenderbuffer();
            gl.bindRenderbuffer(gl.RENDERBUFFER, this.depthRB);
            gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, this.width, this.height);

            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this.texture, 0);
            gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this.depthRB);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return this;
        }

        dispose() {
            const gl = this._gl;
            if (!gl) return;
            if (this.fb) gl.deleteFramebuffer(this.fb);
            if (this.texture) gl.deleteTexture(this.texture);
            if (this.depthRB) gl.deleteRenderbuffer(this.depthRB);
            this.fb = null;
            this.texture = null;
            this.depthRB = null;
        }
    }

    const CompressedTextureLoader = {
        parseBuffer(arrayBuffer) {
            const bytes = new Uint8Array(arrayBuffer);
            // KTX2 magic: 0xAB, 0x4B, 0x54, 0x58, 0x20, 0x32, 0x30, 0xBB, 0x0D, 0x0A, 0x1A, 0x0A
            const isKTX2 = bytes.length >= 44 &&
                bytes[0] === 0xAB && bytes[1] === 0x4B && bytes[2] === 0x54 && bytes[3] === 0x58 &&
                bytes[4] === 0x20 && bytes[5] === 0x32 && bytes[6] === 0x30 && bytes[7] === 0xBB;

            if (isKTX2) {
                const dv = new DataView(arrayBuffer);
                const vkFormat = dv.getUint32(8, true);
                const width = Math.max(1, dv.getUint32(20, true));
                const height = Math.max(1, dv.getUint32(24, true));
                const levelCount = Math.max(1, dv.getUint32(36, true));
                return {
                    format: "ktx2",
                    vkFormat,
                    width,
                    height,
                    levelCount,
                    rawBytes: bytes
                };
            }

            // Basis Universal container check ("sB" / "gB")
            const isBasis = bytes.length >= 24 &&
                ((bytes[0] === 0x73 && bytes[1] === 0x42) || (bytes[0] === 0x67 && bytes[1] === 0x42));
            if (isBasis) {
                const dv = new DataView(arrayBuffer);
                return {
                    format: "basis",
                    width: Math.max(1, dv.getUint16(12, true) || 256),
                    height: Math.max(1, dv.getUint16(14, true) || 256),
                    levelCount: Math.max(1, dv.getUint8(10) || 1),
                    rawBytes: bytes
                };
            }

            return null;
        },

        getSupportedExtensions(gl) {
            return {
                s3tc: gl.getExtension("WEBGL_compressed_texture_s3tc") || gl.getExtension("EXT_texture_compression_s3tc"),
                etc2: gl.getExtension("WEBGL_compressed_texture_etc"),
                astc: gl.getExtension("WEBGL_compressed_texture_astc")
            };
        }
    };

    class Texture {
        constructor(source, options = {}) {
            this.image = null;
            this.glTexture = null;
            this.loaded = false;
            this.flipY = options.flipY !== undefined ? options.flipY : true;
            this.wrapS = options.wrapS || "repeat";
            this.wrapT = options.wrapT || "repeat";
            this.generateMipmaps = options.generateMipmaps !== undefined ? !!options.generateMipmaps : true;
            this.minFilter = options.minFilter || null;
            this.magFilter = options.magFilter || null;
            this.anisotropy = options.anisotropy !== undefined ? options.anisotropy : 4;
            this.compressedData = options.compressedData || null;
            this.onLoad = options.onLoad || null;
            this._needsUpload = false;
            this._gl = null;

            if (source instanceof WebGLRenderTarget) {
                this.renderTarget = source;
                this.loaded = true;
            } else if (source instanceof ArrayBuffer) {
                const parsed = CompressedTextureLoader.parseBuffer(source);
                if (parsed) {
                    this.compressedData = parsed;
                    this.loaded = true;
                    this._needsUpload = true;
                }
            } else if (typeof source === "string") {
                const img = new Image();
                img.crossOrigin = "anonymous";
                img.onload = () => {
                    this.image = img;
                    this.loaded = true;
                    this._needsUpload = true;
                    if (typeof this.onLoad === "function") this.onLoad(this);
                };
                img.src = source;
            } else if (source) {
                this.image = source;
                this.loaded = true;
                this._needsUpload = true;
            }
        }

        static loadCompressed(url, options = {}) {
            const tex = new Texture(null, options);
            fetch(url)
                .then((r) => r.arrayBuffer())
                .then((buf) => {
                    const parsed = CompressedTextureLoader.parseBuffer(buf);
                    if (parsed) {
                        tex.compressedData = parsed;
                        tex.loaded = true;
                        tex._needsUpload = true;
                        if (typeof tex.onLoad === "function") tex.onLoad(tex);
                    }
                })
                .catch((err) => console.error("Compressed texture yüklenemedi:", err));
            return tex;
        }

        static createChecker(size = 256, squares = 8, colorA = "#38bdf8", colorB = "#0f172a") {
            const canvas = document.createElement("canvas");
            canvas.width = size;
            canvas.height = size;
            const ctx = canvas.getContext("2d");
            const step = size / squares;
            for (let y = 0; y < squares; y++) {
                for (let x = 0; x < squares; x++) {
                    ctx.fillStyle = (x + y) % 2 === 0 ? colorA : colorB;
                    ctx.fillRect(x * step, y * step, step, step);
                }
            }
            return new Texture(canvas);
        }

        static createNormalMap(size = 128, strength = 2.5, heightFn = null) {
            const canvas = document.createElement("canvas");
            canvas.width = size;
            canvas.height = size;
            const ctx = canvas.getContext("2d");
            const imgData = ctx.createImageData(size, size);
            const data = imgData.data;

            const hAt = (x, y) => {
                const u = (((x % size) + size) % size) / size;
                const v = (((y % size) + size) % size) / size;
                if (typeof heightFn === "function") return heightFn(u, v);
                return Math.sin(u * Math.PI * 8) * Math.cos(v * Math.PI * 8) * 0.5 + 0.5;
            };

            for (let y = 0; y < size; y++) {
                for (let x = 0; x < size; x++) {
                    const dX = (hAt(x + 1, y) - hAt(x - 1, y)) * strength;
                    const dY = (hAt(x, y + 1) - hAt(x, y - 1)) * strength;
                    const n = Vec3.normalize({ x: -dX, y: -dY, z: 1.0 });
                    const idx = (y * size + x) * 4;
                    data[idx] = Math.floor((n.x * 0.5 + 0.5) * 255);
                    data[idx + 1] = Math.floor((n.y * 0.5 + 0.5) * 255);
                    data[idx + 2] = Math.floor((n.z * 0.5 + 0.5) * 255);
                    data[idx + 3] = 255;
                }
            }
            ctx.putImageData(imgData, 0, 0);
            return new Texture(canvas);
        }

        upload(gl) {
            if (this.renderTarget && this.renderTarget.texture) {
                return this.renderTarget.texture;
            }
            this._gl = gl;

            if (this.compressedData && !this.image) {
                if (!this.glTexture) this.glTexture = gl.createTexture();
                if (this._needsUpload) {
                    const w = this.compressedData.width || 64;
                    const h = this.compressedData.height || 64;
                    gl.bindTexture(gl.TEXTURE_2D, this.glTexture);
                    // Fallback RGBA buffer allocation when transcoder isn't externally attached
                    const rgba = new Uint8Array(w * h * 4);
                    for (let i = 0; i < w * h; i++) {
                        rgba[i * 4] = 175;
                        rgba[i * 4 + 1] = 195;
                        rgba[i * 4 + 2] = 220;
                        rgba[i * 4 + 3] = 255;
                    }
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, rgba);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, this.minFilter || gl.LINEAR);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, this.magFilter || gl.LINEAR);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, this.wrapS === "clamp" ? gl.CLAMP_TO_EDGE : gl.REPEAT);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, this.wrapT === "clamp" ? gl.CLAMP_TO_EDGE : gl.REPEAT);
                    this._needsUpload = false;
                }
                return this.glTexture;
            }

            if (!this.loaded || !this.image) return null;
            if (!this.glTexture) {
                this.glTexture = gl.createTexture();
            }
            if (this._needsUpload) {
                gl.bindTexture(gl.TEXTURE_2D, this.glTexture);
                gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, this.flipY ? 1 : 0);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.image);

                const isPOT = (n) => (n & (n - 1)) === 0 && n > 0;
                const w = this.image.width || 1;
                const h = this.image.height || 1;

                if (isPOT(w) && isPOT(h)) {
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, this.wrapS === "clamp" ? gl.CLAMP_TO_EDGE : gl.REPEAT);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, this.wrapT === "clamp" ? gl.CLAMP_TO_EDGE : gl.REPEAT);
                    if (this.generateMipmaps) {
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, this.minFilter || gl.LINEAR_MIPMAP_LINEAR);
                        gl.generateMipmap(gl.TEXTURE_2D);
                    } else {
                        gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, this.minFilter || gl.LINEAR);
                    }

                    const anisoExt = gl.getExtension("EXT_texture_filter_anisotropic") || gl.getExtension("WEBKIT_EXT_texture_filter_anisotropic");
                    if (anisoExt && this.anisotropy > 1) {
                        const maxAniso = gl.getParameter(anisoExt.MAX_TEXTURE_MAX_ANISOTROPY_EXT) || 1;
                        gl.texParameterf(gl.TEXTURE_2D, anisoExt.TEXTURE_MAX_ANISOTROPY_EXT, Math.min(this.anisotropy, maxAniso));
                    }
                } else {
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                    gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, this.minFilter || gl.LINEAR);
                }
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, this.magFilter || gl.LINEAR);
                this._needsUpload = false;
            }
            return this.glTexture;
        }

        dispose() {
            if (this.glTexture && this._gl) {
                this._gl.deleteTexture(this.glTexture);
            }
            this.glTexture = null;
            this._needsUpload = true;
        }
    }

    class CubeTexture {
        constructor(faces = []) {
            this.faces = new Array(6).fill(null);
            this.glTexture = null;
            this.loadedCount = 0;
            this._needsUpload = false;
            this._gl = null;

            for (let i = 0; i < 6; i++) {
                const src = faces[i];
                if (!src) continue;
                if (typeof src === "string") {
                    const img = new Image();
                    img.crossOrigin = "anonymous";
                    img.onload = () => {
                        this.faces[i] = img;
                        this.loadedCount++;
                        this._needsUpload = true;
                    };
                    img.src = src;
                } else {
                    this.faces[i] = src;
                    this.loadedCount++;
                    this._needsUpload = true;
                }
            }
        }

        static createProcedural(size = 128, topColor = "#0ea5e9", horizonColor = "#93c5fd", bottomColor = "#1e293b") {
            const makeFace = (faceIdx) => {
                const canvas = document.createElement("canvas");
                canvas.width = size;
                canvas.height = size;
                const ctx = canvas.getContext("2d");

                const grad = ctx.createLinearGradient(0, 0, 0, size);
                if (faceIdx === 2) {
                    grad.addColorStop(0, topColor);
                    grad.addColorStop(1, horizonColor);
                } else if (faceIdx === 3) {
                    grad.addColorStop(0, horizonColor);
                    grad.addColorStop(1, bottomColor);
                } else {
                    grad.addColorStop(0, topColor);
                    grad.addColorStop(0.55, horizonColor);
                    grad.addColorStop(1, bottomColor);
                }
                ctx.fillStyle = grad;
                ctx.fillRect(0, 0, size, size);

                ctx.fillStyle = "rgba(255,255,255,0.22)";
                for (let k = 0; k < 18; k++) {
                    const rx = ((k * 73 + faceIdx * 37) % 100) * 0.01 * size;
                    const ry = ((k * 41 + faceIdx * 19) % 100) * 0.01 * size;
                    ctx.beginPath();
                    ctx.arc(rx, ry, 1.5 + (k % 3), 0, Math.PI * 2);
                    ctx.fill();
                }
                return canvas;
            };

            return new CubeTexture([0, 1, 2, 3, 4, 5].map(makeFace));
        }

        upload(gl) {
            if (this.loadedCount < 6) return null;
            this._gl = gl;
            if (!this.glTexture) {
                this.glTexture = gl.createTexture();
            }
            if (this._needsUpload) {
                gl.bindTexture(gl.TEXTURE_CUBE_MAP, this.glTexture);
                gl.pixelStorei(gl.UNPACK_FLIP_Y_WEBGL, 0);
                const targets = [
                    gl.TEXTURE_CUBE_MAP_POSITIVE_X,
                    gl.TEXTURE_CUBE_MAP_NEGATIVE_X,
                    gl.TEXTURE_CUBE_MAP_POSITIVE_Y,
                    gl.TEXTURE_CUBE_MAP_NEGATIVE_Y,
                    gl.TEXTURE_CUBE_MAP_POSITIVE_Z,
                    gl.TEXTURE_CUBE_MAP_NEGATIVE_Z
                ];
                for (let i = 0; i < 6; i++) {
                    gl.texImage2D(targets[i], 0, gl.RGBA, gl.RGBA, gl.UNSIGNED_BYTE, this.faces[i]);
                }
                gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
                this._needsUpload = false;
            }
            return this.glTexture;
        }

        dispose() {
            if (this.glTexture && this._gl) {
                this._gl.deleteTexture(this.glTexture);
            }
            this.glTexture = null;
            this._needsUpload = true;
        }
    }

    // PMREM / Prefiltered Environment Map Generator
    class PMREMGenerator {
        constructor(renderer = null) {
            this.renderer = renderer;
            this.size = 128;
        }

        fromCubeTexture(cubeTex, options = {}) {
            const size = options.size || this.size;
            const blurPassCount = options.blurPasses || 2;
            const srcFaces = cubeTex && cubeTex.faces ? cubeTex.faces : [];

            const makePrefilteredFace = (faceIdx) => {
                const canvas = document.createElement("canvas");
                canvas.width = size;
                canvas.height = size;
                const ctx = canvas.getContext("2d");

                const faceSrc = srcFaces[faceIdx];
                if (faceSrc && (faceSrc.width || faceSrc.videoWidth)) {
                    ctx.drawImage(faceSrc, 0, 0, size, size);
                } else {
                    const grad = ctx.createLinearGradient(0, 0, 0, size);
                    grad.addColorStop(0, "#7dd3fc");
                    grad.addColorStop(0.5, "#cbd5e1");
                    grad.addColorStop(1, "#334155");
                    ctx.fillStyle = grad;
                    ctx.fillRect(0, 0, size, size);
                }

                // Soft prefiltered irradiance/specular blur pass
                if (typeof ctx.filter === "string" && blurPassCount > 0) {
                    const temp = document.createElement("canvas");
                    temp.width = size;
                    temp.height = size;
                    const tctx = temp.getContext("2d");
                    tctx.drawImage(canvas, 0, 0);
                    ctx.save();
                    ctx.filter = `blur(${Math.max(1, blurPassCount * 2)}px)`;
                    ctx.drawImage(temp, 0, 0);
                    ctx.restore();
                }
                return canvas;
            };

            const pmremCube = new CubeTexture([0, 1, 2, 3, 4, 5].map(makePrefilteredFace));
            pmremCube.isPMREM = true;
            return pmremCube;
        }

        fromEquirectangular(imageOrUrl, options = {}) {
            const size = options.size || this.size;
            const createFromImg = (img) => {
                const temp = document.createElement("canvas");
                temp.width = img.width || 256;
                temp.height = img.height || 128;
                const tctx = temp.getContext("2d");
                tctx.drawImage(img, 0, 0);
                const data = tctx.getImageData(0, 0, temp.width, temp.height).data;

                const dirToUV = (dx, dy, dz) => {
                    const len = Math.hypot(dx, dy, dz) || 1;
                    const x = dx / len, y = dy / len, z = dz / len;
                    const lon = Math.atan2(z, x); // [-PI, PI]
                    const lat = Math.asin(Math.max(-1, Math.min(1, y))); // [-PI/2, PI/2]
                    return {
                        u: (lon / (Math.PI * 2)) + 0.5,
                        v: 0.5 - (lat / Math.PI)
                    };
                };

                const makeFace = (faceIdx) => {
                    const outCanvas = document.createElement("canvas");
                    outCanvas.width = size;
                    outCanvas.height = size;
                    const outCtx = outCanvas.getContext("2d");
                    const imgData = outCtx.createImageData(size, size);
                    const dst = imgData.data;

                    for (let py = 0; py < size; py++) {
                        const vFace = (py / (size - 1)) * 2 - 1;
                        for (let px = 0; px < size; px++) {
                            const uFace = (px / (size - 1)) * 2 - 1;
                            let dx = 0, dy = 0, dz = 0;
                            if (faceIdx === 0) { dx = 1; dy = -vFace; dz = -uFace; }      // +X
                            else if (faceIdx === 1) { dx = -1; dy = -vFace; dz = uFace; } // -X
                            else if (faceIdx === 2) { dx = uFace; dy = 1; dz = vFace; }   // +Y
                            else if (faceIdx === 3) { dx = uFace; dy = -1; dz = -vFace; } // -Y
                            else if (faceIdx === 4) { dx = uFace; dy = -vFace; dz = 1; }  // +Z
                            else { dx = -uFace; dy = -vFace; dz = -1; }                    // -Z

                            const uv = dirToUV(dx, dy, dz);
                            const sx = Math.min(temp.width - 1, Math.max(0, Math.floor(uv.u * temp.width)));
                            const sy = Math.min(temp.height - 1, Math.max(0, Math.floor(uv.v * temp.height)));
                            const sIdx = (sy * temp.width + sx) * 4;
                            const dIdx = (py * size + px) * 4;
                            dst[dIdx] = data[sIdx];
                            dst[dIdx + 1] = data[sIdx + 1];
                            dst[dIdx + 2] = data[sIdx + 2];
                            dst[dIdx + 3] = 255;
                        }
                    }
                    outCtx.putImageData(imgData, 0, 0);
                    return outCanvas;
                };

                const cube = new CubeTexture([0, 1, 2, 3, 4, 5].map(makeFace));
                return this.fromCubeTexture(cube, options);
            };

            if (typeof imageOrUrl === "string") {
                const placeholder = CubeTexture.createProcedural(size);
                const img = new Image();
                img.crossOrigin = "anonymous";
                img.onload = () => {
                    const built = createFromImg(img);
                    placeholder.faces = built.faces;
                    placeholder._needsUpload = true;
                    placeholder.loadedCount = 6;
                };
                img.src = imageOrUrl;
                return placeholder;
            }
            return createFromImg(imageOrUrl);
        }
    }

    class Skybox extends Object3D {
        constructor(cubeTexture) {
            super({ name: "Skybox" });
            this.isSkybox = true;
            this.cubeTexture = cubeTexture || CubeTexture.createProcedural();
        }
    }

    // ==========================================
    // FOG
    // ==========================================
    class Fog {
        constructor(color = [0.65, 0.78, 0.92], near = 12, far = 45) {
            this.type = "Fog";
            this.color = color;
            this.near = near;
            this.far = far;
        }
    }

    class FogExp2 {
        constructor(color = [0.65, 0.78, 0.92], density = 0.035) {
            this.type = "FogExp2";
            this.color = color;
            this.density = density;
        }
    }

    // ==========================================
    // MATERIAL SYSTEM, PHYSICAL MATERIAL & SHADER MATERIAL
    // ==========================================
    class Material {
        constructor(options = {}) {
            this.type = "Material";
            this.color = options.color || [1.0, 1.0, 1.0, 1.0];
            this.map = options.map || options.texture || null;
            this.normalMap = options.normalMap || null;
            this.normalScale = options.normalScale !== undefined ? options.normalScale : 1.0;
            this.roughnessMap = options.roughnessMap || null;
            this.aoMap = options.aoMap || null;
            this.aoMapIntensity = options.aoMapIntensity !== undefined ? options.aoMapIntensity : 1.0;
            this.envMap = options.envMap || null;
            this.envMapIntensity = options.envMapIntensity !== undefined ? options.envMapIntensity : 0.65;
            this.emissive = options.emissive || [0.0, 0.0, 0.0];
            this.emissiveIntensity = options.emissiveIntensity !== undefined ? options.emissiveIntensity : 1.0;
            this.opacity = options.opacity !== undefined ? options.opacity : 1.0;
            this.wireframe = !!options.wireframe;
        }
    }

    class MeshBasicMaterial extends Material {
        constructor(options = {}) {
            super(options);
            this.type = "MeshBasicMaterial";
            this.unlit = true;
        }
    }

    class MeshStandardMaterial extends Material {
        constructor(options = {}) {
            super(options);
            this.type = "MeshStandardMaterial";
            this.unlit = false;
            this.roughness = options.roughness !== undefined ? Math.max(0.04, Math.min(1.0, options.roughness)) : 0.45;
            this.metalness = options.metalness !== undefined ? Math.max(0.0, Math.min(1.0, options.metalness)) : 0.15;
            this.specular = options.specular !== undefined ? options.specular : 0.65;
            this.shininess = options.shininess !== undefined ? options.shininess : 32.0;
        }
    }

    class MeshPhysicalMaterial extends MeshStandardMaterial {
        constructor(options = {}) {
            super(options);
            this.type = "MeshPhysicalMaterial";
            this.isPhysicalMaterial = true;
            this.clearcoat = options.clearcoat !== undefined ? Math.max(0.0, Math.min(1.0, options.clearcoat)) : 0.0;
            this.clearcoatRoughness = options.clearcoatRoughness !== undefined ? Math.max(0.02, Math.min(1.0, options.clearcoatRoughness)) : 0.08;
            this.ior = options.ior !== undefined ? Math.max(1.0, options.ior) : 1.5;
            this.transmission = options.transmission !== undefined ? Math.max(0.0, Math.min(1.0, options.transmission)) : 0.0;
            this.thickness = options.thickness !== undefined ? Math.max(0.0, options.thickness) : 0.5;
        }
    }

    class ShaderMaterial extends Material {
        constructor(options = {}) {
            super(options);
            this.type = "ShaderMaterial";
            this.isShaderMaterial = true;
            this.uniforms = options.uniforms || {};
            this.vertexShader = options.vertexShader || `
                attribute vec3 aPosition;
                attribute vec2 aUV;
                uniform mat4 uModel;
                uniform mat4 uView;
                uniform mat4 uProjection;
                varying vec2 vUV;
                void main() {
                    vUV = aUV;
                    gl_Position = uProjection * uView * uModel * vec4(aPosition, 1.0);
                }
            `;
            this.fragmentShader = options.fragmentShader || `
                precision mediump float;
                varying vec2 vUV;
                void main() {
                    gl_FragColor = vec4(vUV.x, vUV.y, 0.85, 1.0);
                }
            `;
            this._program = null;
            this._gl = null;
        }

        dispose() {
            if (this._program && this._gl) {
                this._gl.deleteProgram(this._program);
            }
            this._program = null;
        }
    }

    // ==========================================
    // LIGHTS (DIRECTIONAL, POINT, SPOT, HEMISPHERE)
    // ==========================================
    class Light {
        constructor(options = {}) {
            this.color = options.color || [1.0, 1.0, 1.0];
            this.intensity = options.intensity !== undefined ? options.intensity : 1.0;
        }
    }

    class DirectionalLight extends Light {
        constructor(options = {}) {
            super(options);
            this.type = "DirectionalLight";
            this.position = Object.assign({ x: 5, y: 8, z: 5 }, options.position);
            this.target = Object.assign({ x: 0, y: 0, z: 0 }, options.target);
            this.castShadow = options.castShadow !== undefined ? options.castShadow : true;
            this.shadowBounds = options.shadowBounds || 8;
        }

        getDirection() {
            return Vec3.normalize(Vec3.sub(this.target, this.position));
        }
    }

    class PointLight extends Light {
        constructor(options = {}) {
            super(options);
            this.type = "PointLight";
            this.position = Object.assign({ x: 0, y: 3, z: 2 }, options.position);
            this.distance = options.distance !== undefined ? options.distance : 25.0;
            this.decay = options.decay !== undefined ? options.decay : 1.5;
            this.castShadow = options.castShadow !== undefined ? !!options.castShadow : false;
        }
    }

    class SpotLight extends Light {
        constructor(options = {}) {
            super(options);
            this.type = "SpotLight";
            this.position = Object.assign({ x: 0, y: 6, z: 4 }, options.position);
            this.target = Object.assign({ x: 0, y: 0, z: 0 }, options.target);
            this.distance = options.distance !== undefined ? options.distance : 30.0;
            this.decay = options.decay !== undefined ? options.decay : 1.2;
            this.angle = options.angle !== undefined ? options.angle : Math.PI / 6;
            this.penumbra = options.penumbra !== undefined ? Math.max(0, Math.min(1, options.penumbra)) : 0.25;
        }

        getDirection() {
            return Vec3.normalize(Vec3.sub(this.target, this.position));
        }
    }

    class HemisphereLight extends Light {
        constructor(skyColor = [0.65, 0.82, 1.0], groundColor = [0.25, 0.22, 0.18], intensity = 0.75) {
            super({ color: skyColor, intensity });
            this.type = "HemisphereLight";
            this.skyColor = skyColor;
            this.groundColor = groundColor;
        }
    }

    // ==========================================
    // ANIMATION, BLENDING, LAYERS, SKELETON & BONE HELPER
    // ==========================================
    class Bone {
        constructor(name = "Bone", options = {}) {
            this.name = name;
            this.position = Object.assign({ x: 0, y: 0, z: 0 }, options.position);
            this.rotation = Object.assign({ x: 0, y: 0, z: 0 }, options.rotation);
            this.quaternion = options.quaternion
                ? (typeof options.quaternion.toArray === "function" ? options.quaternion.toArray() : [...options.quaternion])
                : null;
            this.scale = Object.assign({ x: 1, y: 1, z: 1 }, options.scale);
            this.parent = null;
            this.children = [];
            this.offsetMatrix = options.offsetMatrix || Mat4.identity();
            this.worldMatrix = Mat4.identity();
        }

        add(childBone) {
            if (childBone && !this.children.includes(childBone)) {
                childBone.parent = this;
                this.children.push(childBone);
            }
            return this;
        }

        getLocalMatrix() {
            return Mat4.compose(this.position, this.rotation, this.scale, this.quaternion);
        }

        updateWorldMatrix(parentMatrix = null) {
            const local = this.getLocalMatrix();
            if (parentMatrix) {
                Mat4.multiplyInto(this.worldMatrix, parentMatrix, local);
            } else {
                Mat4.copy(this.worldMatrix, local);
            }
            for (let i = 0; i < this.children.length; i++) {
                this.children[i].updateWorldMatrix(this.worldMatrix);
            }
        }
    }

    class Skeleton {
        constructor(bones = [], inverseBindMatrices = null) {
            this.bones = bones;
            this.boneMatrices = new Float32Array(MAX_BONES * 16);
            this.boneInverses = inverseBindMatrices || null;
            if (!this.boneInverses) {
                this.calculateInverseBindMatrices();
            } else {
                this.update();
            }
        }

        calculateInverseBindMatrices() {
            this.update();
            this.boneInverses = this.bones.map((b) => Mat4.invert(b.worldMatrix));
        }

        update() {
            const roots = this.bones.filter((b) => !b.parent);
            for (let i = 0; i < roots.length; i++) {
                roots[i].updateWorldMatrix(null);
            }

            const count = Math.min(this.bones.length, MAX_BONES);
            for (let i = 0; i < count; i++) {
                const bone = this.bones[i];
                const inv = (this.boneInverses && this.boneInverses[i]) ? this.boneInverses[i] : Mat4.identity();
                Mat4.multiplyInto(_scratchM1, bone.worldMatrix, inv);
                this.boneMatrices.set(_scratchM1, i * 16);
            }
        }
    }

    class AnimationClip {
        constructor(name = "Anim", duration = 1.0, tracks = [], loop = true) {
            this.name = name;
            this.duration = duration;
            this.tracks = tracks;
            this.loop = loop;
        }
    }

    class AnimationMixer {
        constructor(rootObject) {
            this.root = rootObject;
            this.clip = null;
            this.secondaryClip = null;
            this.blendFactor = 0.0;
            this._fadeDuration = 0;
            this._fadeElapsed = 0;
            this.time = 0;
            this.secondaryTime = 0;
            this.timeScale = 1.0;
            this.playing = false;
            // Katmanlı / maskeli animasyon kanalları: { clip, weight, time, loop, mask }
            this.layers = [];
        }

        play(clip, options = {}) {
            if (clip) {
                this.clip = clip;
                if (options.reset !== false) {
                    this.time = 0;
                    this.secondaryClip = null;
                    this.blendFactor = 0;
                }
            }
            this.playing = true;
            return this;
        }

        addLayer(clip, options = {}) {
            if (!clip) return null;
            const layer = {
                clip,
                weight: options.weight !== undefined ? Math.max(0, Math.min(1, options.weight)) : 1.0,
                time: options.time || 0,
                loop: options.loop !== undefined ? !!options.loop : clip.loop,
                boneFilter: Array.isArray(options.bones) ? new Set(options.bones) : null,
                active: options.active !== undefined ? !!options.active : true
            };
            this.layers.push(layer);
            this.playing = true;
            return layer;
        }

        setLayerWeight(clipOrName, weight) {
            const w = Math.max(0, Math.min(1, weight));
            for (const l of this.layers) {
                if (l.clip === clipOrName || (l.clip && l.clip.name === clipOrName)) {
                    l.weight = w;
                }
            }
            return this;
        }

        removeLayer(clipOrName) {
            this.layers = this.layers.filter((l) => l.clip !== clipOrName && (!l.clip || l.clip.name !== clipOrName));
            return this;
        }

        crossFadeTo(nextClip, duration = 0.35) {
            if (!nextClip) return this;
            if (!this.clip) {
                this.clip = nextClip;
                this.playing = true;
                return this;
            }
            if (this.clip === nextClip && !this.secondaryClip) {
                this.playing = true;
                return this;
            }
            this.secondaryClip = nextClip;
            this.secondaryTime = 0;
            this._fadeDuration = Math.max(0.01, duration);
            this._fadeElapsed = 0;
            this.blendFactor = 0;
            this.playing = true;
            return this;
        }

        setBlend(factor) {
            this.blendFactor = Math.max(0, Math.min(1, factor));
            return this;
        }

        pause() {
            this.playing = false;
            return this;
        }

        stop(stopAllLayers = false) {
            this.playing = false;
            this.time = 0;
            this.secondaryTime = 0;
            this.blendFactor = 0;
            this.secondaryClip = null;
            if (stopAllLayers) {
                for (const l of this.layers) l.time = 0;
            }
            return this;
        }

        _findBone(name) {
            const skel = this.root && this.root.skeleton;
            if (!skel) return null;
            return skel.bones.find((b) => b.name === name) || null;
        }

        _sampleClip(clip, tVal, weight, boneFilter = null) {
            if (!clip || weight <= 0) return;
            const dur = Math.max(0.0001, clip.duration);
            let t = tVal;
            if (clip.loop) {
                t = ((t % dur) + dur) % dur;
            } else {
                t = Math.max(0, Math.min(dur, t));
            }

            for (let tr = 0; tr < clip.tracks.length; tr++) {
                const track = clip.tracks[tr];
                if (boneFilter && track.boneName && !boneFilter.has(track.boneName)) continue;

                const targetObj = track.boneName ? this._findBone(track.boneName) : this.root;
                if (!targetObj) continue;

                const times = track.times;
                const vals = track.values;
                if (!times || !vals || times.length === 0) continue;

                let idx = 0;
                while (idx < times.length - 2 && t > times[idx + 1]) idx++;

                const t0 = times[idx];
                const t1 = times[Math.min(idx + 1, times.length - 1)];
                const v0 = vals[idx];
                const v1 = vals[Math.min(idx + 1, vals.length - 1)];
                const alpha = t1 > t0 ? Math.max(0, Math.min(1, (t - t0) / (t1 - t0))) : 0;

                if (track.property === "quaternion" && (Array.isArray(v0) || (v0 && "x" in v0))) {
                    const qSample = slerpQuat(v0, v1, alpha);
                    if (!targetObj.quaternion) targetObj.quaternion = [0, 0, 0, 1];
                    targetObj.quaternion = slerpQuat(targetObj.quaternion, qSample, weight);
                } else if (targetObj[track.property]) {
                    const sx = v0.x + (v1.x - v0.x) * alpha;
                    const sy = v0.y + (v1.y - v0.y) * alpha;
                    const sz = v0.z + (v1.z - v0.z) * alpha;
                    targetObj[track.property].x += (sx - targetObj[track.property].x) * weight;
                    targetObj[track.property].y += (sy - targetObj[track.property].y) * weight;
                    targetObj[track.property].z += (sz - targetObj[track.property].z) * weight;
                }
            }
        }

        update(deltaSec) {
            if (!this.playing) return;
            const dt = deltaSec * this.timeScale;

            if (this.clip) {
                this.time += dt;
                if (this.secondaryClip) {
                    this.secondaryTime += dt;
                    this._fadeElapsed += Math.abs(dt);
                    this.blendFactor = Math.min(1.0, this._fadeElapsed / this._fadeDuration);
                    this._sampleClip(this.clip, this.time, 1.0 - this.blendFactor);
                    this._sampleClip(this.secondaryClip, this.secondaryTime, this.blendFactor);

                    if (this.blendFactor >= 1.0) {
                        this.clip = this.secondaryClip;
                        this.time = this.secondaryTime;
                        this.secondaryClip = null;
                        this.blendFactor = 0;
                    }
                } else {
                    this._sampleClip(this.clip, this.time, 1.0);
                }
            }

            for (let i = 0; i < this.layers.length; i++) {
                const layer = this.layers[i];
                if (!layer || !layer.active || !layer.clip || layer.weight <= 0) continue;
                layer.time += dt;
                this._sampleClip(layer.clip, layer.time, layer.weight, layer.boneFilter);
            }

            if (this.root && this.root.skeleton) {
                this.root.skeleton.update();
            }
        }
    }

    // ==========================================
    // GEOMETRIES (BOX, SPHERE, CYLINDER, PLANE, TORUS, CONE, TUBE, LATHE, EXTRUDE)
    // ==========================================
    class Geometry {
        constructor(positions, colors, normals = null, uvs = null, tangents = null, boneIndices = null, boneWeights = null, morphTargets = null, indices = null) {
            this.positions = new Float32Array(positions);
            this.normals = new Float32Array(
                normals && normals.length === positions.length
                    ? normals
                    : expandNormalsFromPositions(positions)
            );
            const vertCount = this.positions.length / 3;
            this.colors = new Float32Array(
                colors && colors.length === vertCount * 4
                    ? colors
                    : expandColorArray([0.85, 0.88, 0.95, 1.0], vertCount)
            );
            this.uvs = new Float32Array(
                uvs && uvs.length === vertCount * 2
                    ? uvs
                    : generateAutoUVs(this.positions, this.normals)
            );
            this.tangents = new Float32Array(
                tangents && tangents.length === positions.length
                    ? tangents
                    : computeTangents(this.positions, this.normals, this.uvs)
            );

            this.boneIndices = (boneIndices && boneIndices.length === vertCount * 4)
                ? new Float32Array(boneIndices)
                : new Float32Array(vertCount * 4);

            if (boneWeights && boneWeights.length === vertCount * 4) {
                this.boneWeights = new Float32Array(boneWeights);
            } else {
                const bw = new Float32Array(vertCount * 4);
                for (let i = 0; i < vertCount; i++) bw[i * 4] = 1.0;
                this.boneWeights = bw;
            }

            this.indices = indices ? new Uint32Array(indices) : null;
            this.morphTargets = Array.isArray(morphTargets) ? morphTargets : [];
            this.vertexCount = vertCount;
            this._gpuCache = new WeakMap();
            this._dirty = true;
            this.computeBoundingSphere();
        }

        computeBoundingSphere() {
            let minX = Infinity, minY = Infinity, minZ = Infinity;
            let maxX = -Infinity, maxY = -Infinity, maxZ = -Infinity;
            for (let i = 0; i < this.positions.length; i += 3) {
                const x = this.positions[i], y = this.positions[i + 1], z = this.positions[i + 2];
                if (x < minX) minX = x; if (x > maxX) maxX = x;
                if (y < minY) minY = y; if (y > maxY) maxY = y;
                if (z < minZ) minZ = z; if (z > maxZ) maxZ = z;
            }
            if (!isFinite(minX)) {
                this.boundingCenter = { x: 0, y: 0, z: 0 };
                this.boundingRadius = 1.0;
                return;
            }
            const cx = (minX + maxX) * 0.5;
            const cy = (minY + maxY) * 0.5;
            const cz = (minZ + maxZ) * 0.5;
            let maxR2 = 0;
            for (let i = 0; i < this.positions.length; i += 3) {
                const dx = this.positions[i] - cx;
                const dy = this.positions[i + 1] - cy;
                const dz = this.positions[i + 2] - cz;
                const r2 = dx * dx + dy * dy + dz * dz;
                if (r2 > maxR2) maxR2 = r2;
            }
            this.boundingCenter = { x: cx, y: cy, z: cz };
            this.boundingRadius = Math.sqrt(maxR2) || 0.5;
        }

        applySkinWeights(fn) {
            for (let i = 0; i < this.vertexCount; i++) {
                const x = this.positions[i * 3];
                const y = this.positions[i * 3 + 1];
                const z = this.positions[i * 3 + 2];
                const res = fn({ x, y, z }, i) || { indices: [0, 0, 0, 0], weights: [1, 0, 0, 0] };
                const wSum = (res.weights[0] || 0) + (res.weights[1] || 0) + (res.weights[2] || 0) + (res.weights[3] || 0) || 1;
                for (let k = 0; k < 4; k++) {
                    this.boneIndices[i * 4 + k] = res.indices[k] || 0;
                    this.boneWeights[i * 4 + k] = (res.weights[k] || 0) / wSum;
                }
            }
            this._dirty = true;
            return this;
        }

        clone() {
            return new Geometry(
                Array.from(this.positions),
                Array.from(this.colors),
                Array.from(this.normals),
                Array.from(this.uvs),
                Array.from(this.tangents),
                Array.from(this.boneIndices),
                Array.from(this.boneWeights),
                this.morphTargets.map((mt) => ({
                    positions: new Float32Array(mt.positions),
                    normals: mt.normals ? new Float32Array(mt.normals) : undefined
                })),
                this.indices ? Array.from(this.indices) : null
            );
        }

        dispose(gl = null) {
            const targetGL = gl || this._lastGL;
            if (!targetGL || !this._lastCached) return;
            const c = this._lastCached;
            for (const buf of c.buffers || []) {
                if (buf) targetGL.deleteBuffer(buf);
            }
            if (c.vao && typeof targetGL.deleteVertexArray === "function") {
                targetGL.deleteVertexArray(c.vao);
            }
            this._lastCached = null;
            this._dirty = true;
        }
    }

    class BoxGeometry extends Geometry {
        constructor(width = 1, height = 1, depth = 1, color = [1, 1, 1, 1]) {
            const w = width / 2, h = height / 2, d = depth / 2;
            const positions = [
                -w, -h, d,   w, -h, d,   w,  h, d,   -w, -h, d,   w,  h, d,  -w,  h, d,
                -w, -h, -d, -w,  h, -d,   w,  h, -d,  -w, -h, -d,  w,  h, -d,   w, -h, -d,
                -w,  h, -d, -w,  h,  d,   w,  h,  d,  -w,  h, -d,  w,  h,  d,   w,  h, -d,
                -w, -h, -d,  w, -h, -d,   w, -h,  d,  -w, -h, -d,  w, -h,  d,  -w, -h,  d,
                 w, -h, -d,  w,  h, -d,   w,  h,  d,   w, -h, -d,  w,  h,  d,   w, -h,  d,
                -w, -h, -d, -w, -h,  d,  -w,  h,  d,  -w, -h, -d, -w,  h,  d,  -w,  h, -d
            ];
            const faceUV = [0, 0,  1, 0,  1, 1,   0, 0,  1, 1,  0, 1];
            const uvs = [];
            for (let f = 0; f < 6; f++) uvs.push(...faceUV);
            super(positions, expandColorArray(color, 36), null, uvs);
        }
    }

    class SphereGeometry extends Geometry {
        constructor(radius = 0.8, widthSegments = 24, heightSegments = 16, color = [1, 1, 1, 1]) {
            const wSegs = Math.max(4, widthSegments);
            const hSegs = Math.max(3, heightSegments);
            const grid = [], uvGrid = [];
            for (let iy = 0; iy <= hSegs; iy++) {
                const v = iy / hSegs;
                const phi = v * Math.PI;
                const row = [], uvRow = [];
                for (let ix = 0; ix <= wSegs; ix++) {
                    const u = ix / wSegs;
                    const theta = u * Math.PI * 2;
                    row.push([
                        -radius * Math.cos(theta) * Math.sin(phi),
                        radius * Math.cos(phi),
                        radius * Math.sin(theta) * Math.sin(phi)
                    ]);
                    uvRow.push([u, 1 - v]);
                }
                grid.push(row);
                uvGrid.push(uvRow);
            }
            const positions = [], uvs = [];
            for (let iy = 0; iy < hSegs; iy++) {
                for (let ix = 0; ix < wSegs; ix++) {
                    const a = grid[iy][ix], ua = uvGrid[iy][ix];
                    const b = grid[iy + 1][ix], ub = uvGrid[iy + 1][ix];
                    const c = grid[iy + 1][ix + 1], uc = uvGrid[iy + 1][ix + 1];
                    const d = grid[iy][ix + 1], ud = uvGrid[iy][ix + 1];
                    if (iy !== 0) { positions.push(...a, ...b, ...d); uvs.push(...ua, ...ub, ...ud); }
                    if (iy !== hSegs - 1) { positions.push(...b, ...c, ...d); uvs.push(...ub, ...uc, ...ud); }
                }
            }
            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class CylinderGeometry extends Geometry {
        constructor(radiusTop = 0.5, radiusBottom = 0.5, height = 1.4, segments = 24, color = [1, 1, 1, 1]) {
            const segs = Math.max(3, segments);
            const halfH = height / 2;
            const positions = [], uvs = [];
            for (let i = 0; i < segs; i++) {
                const u0 = i / segs, u1 = (i + 1) / segs;
                const t0 = u0 * Math.PI * 2, t1 = u1 * Math.PI * 2;
                const xTop0 = Math.cos(t0) * radiusTop, zTop0 = Math.sin(t0) * radiusTop;
                const xTop1 = Math.cos(t1) * radiusTop, zTop1 = Math.sin(t1) * radiusTop;
                const xBot0 = Math.cos(t0) * radiusBottom, zBot0 = Math.sin(t0) * radiusBottom;
                const xBot1 = Math.cos(t1) * radiusBottom, zBot1 = Math.sin(t1) * radiusBottom;

                positions.push(xBot0, -halfH, zBot0, xTop0, halfH, zTop0, xTop1, halfH, zTop1);
                uvs.push(u0, 0, u0, 1, u1, 1);
                positions.push(xBot0, -halfH, zBot0, xTop1, halfH, zTop1, xBot1, -halfH, zBot1);
                uvs.push(u0, 0, u1, 1, u1, 0);

                if (radiusTop > 0) {
                    positions.push(0, halfH, 0, xTop0, halfH, zTop0, xTop1, halfH, zTop1);
                    uvs.push(0.5, 0.5, Math.cos(t0) * 0.5 + 0.5, Math.sin(t0) * 0.5 + 0.5, Math.cos(t1) * 0.5 + 0.5, Math.sin(t1) * 0.5 + 0.5);
                }
                if (radiusBottom > 0) {
                    positions.push(0, -halfH, 0, xBot1, -halfH, zBot1, xBot0, -halfH, zBot0);
                    uvs.push(0.5, 0.5, Math.cos(t1) * 0.5 + 0.5, Math.sin(t1) * 0.5 + 0.5, Math.cos(t0) * 0.5 + 0.5, Math.sin(t0) * 0.5 + 0.5);
                }
            }
            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class ConeGeometry extends CylinderGeometry {
        constructor(radius = 0.6, height = 1.4, segments = 24, color = [1, 1, 1, 1]) {
            super(0.0, radius, height, segments, color);
        }
    }

    class PlaneGeometry extends Geometry {
        constructor(width = 16, depth = 16, color = [1, 1, 1, 1], repeat = 8) {
            const w = width / 2, d = depth / 2;
            const positions = [
                -w, 0, -d,  -w, 0,  d,   w, 0,  d,
                -w, 0, -d,   w, 0,  d,   w, 0, -d
            ];
            const uvs = [0, 0,  0, repeat,  repeat, repeat,  0, 0,  repeat, repeat,  repeat, 0];
            super(positions, expandColorArray(color, 6), null, uvs);
        }
    }

    class TorusGeometry extends Geometry {
        constructor(radius = 0.8, tube = 0.25, radialSegments = 16, tubularSegments = 32, color = [1, 1, 1, 1]) {
            const rSegs = Math.max(4, radialSegments);
            const tSegs = Math.max(6, tubularSegments);
            const positions = [], uvs = [];

            const pt = (u, v) => {
                const theta = u * Math.PI * 2;
                const phi = v * Math.PI * 2;
                const x = (radius + tube * Math.cos(phi)) * Math.cos(theta);
                const y = tube * Math.sin(phi);
                const z = (radius + tube * Math.cos(phi)) * Math.sin(theta);
                return [x, y, z];
            };

            for (let i = 0; i < tSegs; i++) {
                const u0 = i / tSegs, u1 = (i + 1) / tSegs;
                for (let j = 0; j < rSegs; j++) {
                    const v0 = j / rSegs, v1 = (j + 1) / rSegs;
                    const p00 = pt(u0, v0), p10 = pt(u1, v0), p11 = pt(u1, v1), p01 = pt(u0, v1);
                    positions.push(...p00, ...p10, ...p11, ...p00, ...p11, ...p01);
                    uvs.push(u0, v0, u1, v0, u1, v1, u0, v0, u1, v1, u0, v1);
                }
            }
            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class TubeGeometry extends Geometry {
        constructor(curve, tubularSegments = 48, radius = 0.15, radialSegments = 12, color = [1, 1, 1, 1]) {
            const tSegs = Math.max(4, tubularSegments);
            const rSegs = Math.max(3, radialSegments);
            const positions = [], uvs = [];
            const upRef = { x: 0, y: 1, z: 0 };
            const altRef = { x: 1, y: 0, z: 0 };

            const ringAt = (t) => {
                const center = curve.getPointAt(t);
                const tangent = curve.getTangentAt(t);
                const ref = Math.abs(Vec3.dot(tangent, upRef)) > 0.95 ? altRef : upRef;
                const normal = Vec3.normalize(Vec3.cross(tangent, ref));
                const binormal = Vec3.normalize(Vec3.cross(tangent, normal));
                const ring = [];
                for (let j = 0; j <= rSegs; j++) {
                    const ang = (j / rSegs) * Math.PI * 2;
                    const cosA = Math.cos(ang), sinA = Math.sin(ang);
                    ring.push([
                        center.x + radius * (cosA * normal.x + sinA * binormal.x),
                        center.y + radius * (cosA * normal.y + sinA * binormal.y),
                        center.z + radius * (cosA * normal.z + sinA * binormal.z)
                    ]);
                }
                return ring;
            };

            let prevRing = ringAt(0);
            for (let i = 0; i < tSegs; i++) {
                const u0 = i / tSegs, u1 = (i + 1) / tSegs;
                const nextRing = ringAt(u1);
                for (let j = 0; j < rSegs; j++) {
                    const v0 = j / rSegs, v1 = (j + 1) / rSegs;
                    const a = prevRing[j], b = nextRing[j], c = nextRing[j + 1], d = prevRing[j + 1];
                    positions.push(...a, ...b, ...c, ...a, ...c, ...d);
                    uvs.push(u0, v0, u1, v0, u1, v1, u0, v0, u1, v1, u0, v1);
                }
                prevRing = nextRing;
            }
            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class LatheGeometry extends Geometry {
        constructor(profilePoints = [], segments = 24, color = [1, 1, 1, 1]) {
            const pts = profilePoints.length >= 2
                ? profilePoints
                : [{ x: 0.05, y: -0.8 }, { x: 0.55, y: -0.3 }, { x: 0.35, y: 0.3 }, { x: 0.65, y: 0.8 }];
            const segs = Math.max(3, segments);
            const positions = [], uvs = [];

            for (let i = 0; i < segs; i++) {
                const u0 = i / segs, u1 = (i + 1) / segs;
                const t0 = u0 * Math.PI * 2, t1 = u1 * Math.PI * 2;
                for (let j = 0; j < pts.length - 1; j++) {
                    const v0 = j / (pts.length - 1), v1 = (j + 1) / (pts.length - 1);
                    const p0 = pts[j], p1 = pts[j + 1];
                    const r0 = p0.x || 0, y0 = p0.y || 0;
                    const r1 = p1.x || 0, y1 = p1.y || 0;

                    const a = [Math.cos(t0) * r0, y0, Math.sin(t0) * r0];
                    const b = [Math.cos(t0) * r1, y1, Math.sin(t0) * r1];
                    const c = [Math.cos(t1) * r1, y1, Math.sin(t1) * r1];
                    const d = [Math.cos(t1) * r0, y0, Math.sin(t1) * r0];

                    positions.push(...a, ...b, ...c, ...a, ...c, ...d);
                    uvs.push(u0, v0, u0, v1, u1, v1, u0, v0, u1, v1, u1, v0);
                }
            }
            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class ExtrudeGeometry extends Geometry {
        constructor(shapeOrPoints, options = {}, color = [1, 1, 1, 1]) {
            const shape = shapeOrPoints instanceof Shape ? shapeOrPoints : new Shape(shapeOrPoints || []);
            const depth = options.depth !== undefined ? options.depth : 0.4;
            const curveSegments = options.curveSegments || 12;
            const bevelEnabled = !!options.bevelEnabled;
            const bevelThickness = bevelEnabled ? (options.bevelThickness !== undefined ? options.bevelThickness : 0.05) : 0;
            const bevelSize = bevelEnabled ? (options.bevelSize !== undefined ? options.bevelSize : 0.05) : 0;

            const outerPts = shape.getPoints(curveSegments);
            const holePtsList = (shape.holes || []).map((h) => h.getPoints(curveSegments));
            const merged = _mergeShapeWithHoles(outerPts, holePtsList);
            const capTris = _triangulatePolygon2D(merged);

            let cx = 0, cy = 0;
            if (merged.length > 0) {
                for (const p of merged) { cx += p.x; cy += p.y; }
                cx /= merged.length; cy /= merged.length;
            }
            const scalePoint = (p, extraExpand) => {
                if (!extraExpand) return { x: p.x, y: p.y };
                const vx = p.x - cx, vy = p.y - cy;
                const len = Math.hypot(vx, vy) || 1;
                return { x: p.x + (vx / len) * extraExpand, y: p.y + (vy / len) * extraExpand };
            };

            const positions = [];
            const uvs = [];
            const zFront = depth * 0.5;
            const zBack = -depth * 0.5;

            // Ön kapak (+Z)
            for (const tri of capTris) {
                const p0 = scalePoint(tri[0], bevelSize);
                const p1 = scalePoint(tri[1], bevelSize);
                const p2 = scalePoint(tri[2], bevelSize);
                positions.push(p0.x, p0.y, zFront + bevelThickness, p1.x, p1.y, zFront + bevelThickness, p2.x, p2.y, zFront + bevelThickness);
                uvs.push(p0.x * 0.5 + 0.5, p0.y * 0.5 + 0.5, p1.x * 0.5 + 0.5, p1.y * 0.5 + 0.5, p2.x * 0.5 + 0.5, p2.y * 0.5 + 0.5);
            }

            // Arka kapak (-Z)
            for (const tri of capTris) {
                const p0 = scalePoint(tri[0], bevelSize);
                const p1 = scalePoint(tri[2], bevelSize);
                const p2 = scalePoint(tri[1], bevelSize);
                positions.push(p0.x, p0.y, zBack - bevelThickness, p1.x, p1.y, zBack - bevelThickness, p2.x, p2.y, zBack - bevelThickness);
                uvs.push(p0.x * 0.5 + 0.5, p0.y * 0.5 + 0.5, p1.x * 0.5 + 0.5, p1.y * 0.5 + 0.5, p2.x * 0.5 + 0.5, p2.y * 0.5 + 0.5);
            }

            // Yan duvarlar (dış kontur + delik konturları)
            const extrudeContours = [outerPts, ...holePtsList];
            for (const contour of extrudeContours) {
                if (!contour || contour.length < 2) continue;
                for (let i = 0; i < contour.length; i++) {
                    const a = contour[i];
                    const b = contour[(i + 1) % contour.length];
                    const aE = scalePoint(a, bevelSize);
                    const bE = scalePoint(b, bevelSize);
                    const u0 = i / contour.length;
                    const u1 = (i + 1) / contour.length;

                    const zTop = zFront + bevelThickness;
                    const zBot = zBack - bevelThickness;

                    positions.push(
                        aE.x, aE.y, zBot,  aE.x, aE.y, zTop,  bE.x, bE.y, zTop,
                        aE.x, aE.y, zBot,  bE.x, bE.y, zTop,  bE.x, bE.y, zBot
                    );
                    uvs.push(u0, 0, u0, 1, u1, 1, u0, 0, u1, 1, u1, 0);
                }
            }

            super(positions, expandColorArray(color, positions.length / 3), null, uvs);
        }
    }

    class ModelBuilder {
        constructor() {
            this._positions = [];
            this._colors = [];
            this._normals = [];
            this._uvs = [];
            this._boneIndices = [];
            this._boneWeights = [];
        }

        addPart(geometry, options = {}) {
            if (!geometry) return this;
            const mat = Mat4.compose(
                options.position || { x: 0, y: 0, z: 0 },
                options.rotation || { x: 0, y: 0, z: 0 },
                options.scale || { x: 1, y: 1, z: 1 }
            );
            const gPos = geometry.positions, gCol = geometry.colors, gNorm = geometry.normals, gUv = geometry.uvs;
            const customColor = options.color;
            const uvScale = options.uvScale || 1;
            const boneIdx = options.boneIndex !== undefined ? options.boneIndex : null;

            for (let i = 0; i < gPos.length; i += 3) {
                const tp = Mat4.transformPoint(mat, gPos[i], gPos[i + 1], gPos[i + 2]);
                this._positions.push(tp.x, tp.y, tp.z);

                const tn = Mat4.transformNormal(mat, gNorm[i], gNorm[i + 1], gNorm[i + 2]);
                this._normals.push(tn.x, tn.y, tn.z);

                const vIdx = i / 3;
                if (Array.isArray(customColor) && customColor.length >= 3) {
                    this._colors.push(customColor[0], customColor[1], customColor[2], customColor[3] !== undefined ? customColor[3] : 1.0);
                } else {
                    this._colors.push(gCol[vIdx * 4], gCol[vIdx * 4 + 1], gCol[vIdx * 4 + 2], gCol[vIdx * 4 + 3]);
                }

                this._uvs.push((gUv[vIdx * 2] || 0) * uvScale, (gUv[vIdx * 2 + 1] || 0) * uvScale);

                if (boneIdx !== null) {
                    this._boneIndices.push(boneIdx, 0, 0, 0);
                    this._boneWeights.push(1, 0, 0, 0);
                } else {
                    this._boneIndices.push(geometry.boneIndices[vIdx * 4], geometry.boneIndices[vIdx * 4 + 1], geometry.boneIndices[vIdx * 4 + 2], geometry.boneIndices[vIdx * 4 + 3]);
                    this._boneWeights.push(geometry.boneWeights[vIdx * 4], geometry.boneWeights[vIdx * 4 + 1], geometry.boneWeights[vIdx * 4 + 2], geometry.boneWeights[vIdx * 4 + 3]);
                }
            }
            return this;
        }

        build() {
            return new Geometry(this._positions, this._colors, this._normals, this._uvs, null, this._boneIndices, this._boneWeights);
        }
    }

    const OBJLoader = {
        parse(objText, defaultColor = [0.78, 0.85, 0.96, 1.0]) {
            const rawVerts = [], rawNormals = [], rawUVs = [];
            const positions = [], normals = [], uvs = [];
            const lines = String(objText || "").split(/\r?\n/);

            const resolveVertex = (token) => {
                const parts = token.split("/");
                let vIdx = parseInt(parts[0], 10);
                vIdx = vIdx < 0 ? rawVerts.length + vIdx : vIdx - 1;
                const v = rawVerts[vIdx] || [0, 0, 0];

                let uv = null;
                if (parts.length >= 2 && parts[1] !== "") {
                    let tIdx = parseInt(parts[1], 10);
                    tIdx = tIdx < 0 ? rawUVs.length + tIdx : tIdx - 1;
                    uv = rawUVs[tIdx] || null;
                }

                let n = null;
                if (parts.length >= 3 && parts[2] !== "") {
                    let nIdx = parseInt(parts[2], 10);
                    nIdx = nIdx < 0 ? rawNormals.length + nIdx : nIdx - 1;
                    n = rawNormals[nIdx] || null;
                }
                return { v, uv, n };
            };

            for (let i = 0; i < lines.length; i++) {
                const line = lines[i].trim();
                if (!line || line.startsWith("#")) continue;
                const tokens = line.split(/\s+/);
                const tag = tokens[0];
                if (tag === "v" && tokens.length >= 4) {
                    rawVerts.push([parseFloat(tokens[1]) || 0, parseFloat(tokens[2]) || 0, parseFloat(tokens[3]) || 0]);
                } else if (tag === "vt" && tokens.length >= 3) {
                    rawUVs.push([parseFloat(tokens[1]) || 0, parseFloat(tokens[2]) || 0]);
                } else if (tag === "vn" && tokens.length >= 4) {
                    rawNormals.push([parseFloat(tokens[1]) || 0, parseFloat(tokens[2]) || 0, parseFloat(tokens[3]) || 0]);
                } else if (tag === "f" && tokens.length >= 4) {
                    const faceVerts = tokens.slice(1).map(resolveVertex);
                    for (let k = 1; k < faceVerts.length - 1; k++) {
                        const a = faceVerts[0], b = faceVerts[k], c = faceVerts[k + 1];
                        positions.push(...a.v, ...b.v, ...c.v);
                        uvs.push(...(a.uv || [0, 0]), ...(b.uv || [1, 0]), ...(c.uv || [1, 1]));
                        if (a.n && b.n && c.n) {
                            normals.push(...a.n, ...b.n, ...c.n);
                        } else {
                            const fn = computeTriangleNormal(a.v[0], a.v[1], a.v[2], b.v[0], b.v[1], b.v[2], c.v[0], c.v[1], c.v[2]);
                            normals.push(...fn, ...fn, ...fn);
                        }
                    }
                }
            }
            return new Geometry(positions, expandColorArray(defaultColor, positions.length / 3), normals, uvs);
        }
    };

    // ==========================================
    // GLTF / GLB LOADER
    // ==========================================
    const GLTFLoader = {
        _componentSize(type) {
            switch (type) {
                case 5120:
                case 5121:
                    return 1;
                case 5122:
                case 5123:
                    return 2;
                case 5125:
                case 5126:
                    return 4;
                default:
                    return 4;
            }
        },

        _numComponents(typeStr) {
            switch (typeStr) {
                case "SCALAR": return 1;
                case "VEC2": return 2;
                case "VEC3": return 3;
                case "VEC4":
                case "MAT2": return 4;
                case "MAT3": return 9;
                case "MAT4": return 16;
                default: return 1;
            }
        },

        _readAccessor(gltf, binBuffer, accessorIdx) {
            const acc = gltf.accessors[accessorIdx];
            if (!acc) return [];
            const numComp = this._numComponents(acc.type);
            const compSize = this._componentSize(acc.componentType);
            const count = acc.count || 0;
            const view = acc.bufferView !== undefined ? gltf.bufferViews[acc.bufferView] : null;
            const byteOffset = (view ? (view.byteOffset || 0) : 0) + (acc.byteOffset || 0);
            const byteStride = (view && view.byteStride) ? view.byteStride : numComp * compSize;
            const dv = new DataView(binBuffer);
            const out = new Array(count * numComp);

            for (let i = 0; i < count; i++) {
                const base = byteOffset + i * byteStride;
                for (let c = 0; c < numComp; c++) {
                    const p = base + c * compSize;
                    let val = 0;
                    if (acc.componentType === 5126) val = dv.getFloat32(p, true);
                    else if (acc.componentType === 5123) val = dv.getUint16(p, true);
                    else if (acc.componentType === 5125) val = dv.getUint32(p, true);
                    else if (acc.componentType === 5122) val = dv.getInt16(p, true);
                    else if (acc.componentType === 5121) val = dv.getUint8(p);
                    else if (acc.componentType === 5120) val = dv.getInt8(p);

                    if (acc.normalized) {
                        if (acc.componentType === 5121) val /= 255;
                        else if (acc.componentType === 5123) val /= 65535;
                        else if (acc.componentType === 5120) val = Math.max(-1, val / 127);
                        else if (acc.componentType === 5122) val = Math.max(-1, val / 32767);
                    }
                    out[i * numComp + c] = val;
                }
            }
            return out;
        },

        _base64ToArrayBuffer(b64) {
            const binStr = atob(b64);
            const len = binStr.length;
            const bytes = new Uint8Array(len);
            for (let i = 0; i < len; i++) bytes[i] = binStr.charCodeAt(i);
            return bytes.buffer;
        },

        _extractGLB(arrayBuffer) {
            const dv = new DataView(arrayBuffer);
            const magic = dv.getUint32(0, true);
            if (magic !== 0x46546C67) {
                throw new Error("Geçersiz GLB başlığı.");
            }
            const totalLen = dv.getUint32(8, true);
            let offset = 12;
            let jsonObj = null;
            let binChunk = null;

            while (offset + 8 <= totalLen && offset + 8 <= dv.byteLength) {
                const chunkLen = dv.getUint32(offset, true);
                const chunkType = dv.getUint32(offset + 4, true);
                const dataStart = offset + 8;
                const dataEnd = Math.min(dv.byteLength, dataStart + chunkLen);

                if (chunkType === 0x4E4F534A) {
                    const jsonBytes = new Uint8Array(arrayBuffer, dataStart, dataEnd - dataStart);
                    jsonObj = JSON.parse(new TextDecoder("utf-8").decode(jsonBytes));
                } else if (chunkType === 0x004E4942) {
                    binChunk = arrayBuffer.slice(dataStart, dataEnd);
                }
                offset = dataStart + chunkLen;
            }
            if (!jsonObj) throw new Error("GLB içinde JSON chunk bulunamadı.");
            return { gltf: jsonObj, binBuffer: binChunk || new ArrayBuffer(0) };
        },

        _buildMaterial(gltf, matIdx, binBuffer) {
            if (matIdx === undefined || !gltf.materials || !gltf.materials[matIdx]) {
                return new MeshStandardMaterial({ color: [0.82, 0.86, 0.94, 1.0], roughness: 0.45, metalness: 0.15 });
            }
            const gMat = gltf.materials[matIdx];
            const pbr = gMat.pbrMetallicRoughness || {};
            const baseCol = pbr.baseColorFactor || [1, 1, 1, 1];
            const roughness = pbr.roughnessFactor !== undefined ? pbr.roughnessFactor : 0.5;
            const metalness = pbr.metallicFactor !== undefined ? pbr.metallicFactor : 0.1;
            const emissive = gMat.emissiveFactor || [0, 0, 0];

            let mapTex = null;
            if (pbr.baseColorTexture && gltf.textures && gltf.images) {
                const texInfo = gltf.textures[pbr.baseColorTexture.index];
                const imgInfo = texInfo && gltf.images[texInfo.source];
                if (imgInfo && imgInfo.uri) {
                    mapTex = new Texture(imgInfo.uri);
                } else if (imgInfo && imgInfo.bufferView !== undefined && gltf.bufferViews) {
                    const bv = gltf.bufferViews[imgInfo.bufferView];
                    const bytes = new Uint8Array(binBuffer, bv.byteOffset || 0, bv.byteLength);
                    let binStr = "";
                    for (let i = 0; i < bytes.length; i++) binStr += String.fromCharCode(bytes[i]);
                    const mime = imgInfo.mimeType || "image/png";
                    mapTex = new Texture("data:" + mime + ";base64," + btoa(binStr));
                }
            }

            return new MeshStandardMaterial({
                color: baseCol,
                map: mapTex,
                roughness,
                metalness,
                emissive,
                opacity: baseCol[3] !== undefined ? baseCol[3] : 1.0
            });
        },

        _buildSkeletons(gltf, binBuffer, boneByNodeIdx) {
            const skeletons = [];
            if (Array.isArray(gltf.skins)) {
                for (const gSkin of gltf.skins) {
                    const jointIndices = gSkin.joints || [];
                    const bones = jointIndices.map((idx) => boneByNodeIdx.get(idx) || new Bone("Bone_" + idx));
                    let invBindList = null;
                    if (gSkin.inverseBindMatrices !== undefined) {
                        const rawMatData = this._readAccessor(gltf, binBuffer, gSkin.inverseBindMatrices);
                        invBindList = [];
                        for (let i = 0; i < bones.length; i++) {
                            const slice = rawMatData.slice(i * 16, i * 16 + 16);
                            invBindList.push(slice.length === 16 ? new Float32Array(slice) : Mat4.identity());
                        }
                    }
                    skeletons.push(new Skeleton(bones, invBindList));
                }
            }
            return skeletons;
        },

        parse(input, externalBuffer = null) {
            let gltf = null;
            let binBuffer = externalBuffer || new ArrayBuffer(0);

            if (input instanceof ArrayBuffer) {
                const extracted = this._extractGLB(input);
                gltf = extracted.gltf;
                binBuffer = extracted.binBuffer;
            } else if (typeof input === "string") {
                gltf = JSON.parse(input);
            } else if (input && typeof input === "object") {
                gltf = input;
            } else {
                throw new Error("GLTFLoader.parse için ArrayBuffer veya glTF JSON gerekli.");
            }

            if (!externalBuffer && gltf.buffers && gltf.buffers[0] && typeof gltf.buffers[0].uri === "string") {
                const uri = gltf.buffers[0].uri;
                const b64Idx = uri.indexOf(";base64,");
                if (b64Idx !== -1) {
                    binBuffer = this._base64ToArrayBuffer(uri.slice(b64Idx + 8));
                }
            }

            const gltfMeshes = gltf.meshes || [];
            const gltfNodes = gltf.nodes || [];
            const meshesByGltfMeshIdx = [];
            const allMeshes = [];

            for (let mIdx = 0; mIdx < gltfMeshes.length; mIdx++) {
                const gMesh = gltfMeshes[mIdx];
                const prims = gMesh.primitives || [];
                const createdForMesh = [];

                for (let pIdx = 0; pIdx < prims.length; pIdx++) {
                    const prim = prims[pIdx];
                    const attrs = prim.attributes || {};
                    if (attrs.POSITION === undefined) continue;

                    const rawPos = this._readAccessor(gltf, binBuffer, attrs.POSITION);
                    const rawNorm = attrs.NORMAL !== undefined ? this._readAccessor(gltf, binBuffer, attrs.NORMAL) : null;
                    const rawUV = attrs.TEXCOORD_0 !== undefined ? this._readAccessor(gltf, binBuffer, attrs.TEXCOORD_0) : null;
                    const rawCol = attrs.COLOR_0 !== undefined ? this._readAccessor(gltf, binBuffer, attrs.COLOR_0) : null;
                    const rawJoints = attrs.JOINTS_0 !== undefined ? this._readAccessor(gltf, binBuffer, attrs.JOINTS_0) : null;
                    const rawWeights = attrs.WEIGHTS_0 !== undefined ? this._readAccessor(gltf, binBuffer, attrs.WEIGHTS_0) : null;
                    const indices = prim.indices !== undefined ? this._readAccessor(gltf, binBuffer, prim.indices) : null;

                    const positions = [];
                    const normals = [];
                    const uvs = [];
                    const colors = [];
                    const boneIndices = [];
                    const boneWeights = [];

                    const pushVertex = (vIdx) => {
                        positions.push(rawPos[vIdx * 3] || 0, rawPos[vIdx * 3 + 1] || 0, rawPos[vIdx * 3 + 2] || 0);
                        if (rawNorm) {
                            normals.push(rawNorm[vIdx * 3] || 0, rawNorm[vIdx * 3 + 1] || 1, rawNorm[vIdx * 3 + 2] || 0);
                        }
                        if (rawUV) {
                            uvs.push(rawUV[vIdx * 2] || 0, 1.0 - (rawUV[vIdx * 2 + 1] || 0));
                        }
                        if (rawCol) {
                            const stride = rawCol.length === rawPos.length ? 3 : 4;
                            colors.push(
                                rawCol[vIdx * stride] || 1,
                                rawCol[vIdx * stride + 1] || 1,
                                rawCol[vIdx * stride + 2] || 1,
                                stride === 4 ? (rawCol[vIdx * 4 + 3] !== undefined ? rawCol[vIdx * 4 + 3] : 1) : 1
                            );
                        } else {
                            colors.push(1, 1, 1, 1);
                        }

                        if (rawJoints && rawWeights) {
                            boneIndices.push(
                                rawJoints[vIdx * 4] || 0,
                                rawJoints[vIdx * 4 + 1] || 0,
                                rawJoints[vIdx * 4 + 2] || 0,
                                rawJoints[vIdx * 4 + 3] || 0
                            );
                            boneWeights.push(
                                rawWeights[vIdx * 4] || 0,
                                rawWeights[vIdx * 4 + 1] || 0,
                                rawWeights[vIdx * 4 + 2] || 0,
                                rawWeights[vIdx * 4 + 3] || 0
                            );
                        } else {
                            boneIndices.push(0, 0, 0, 0);
                            boneWeights.push(1, 0, 0, 0);
                        }
                    };

                    if (indices && indices.length > 0) {
                        for (let i = 0; i < indices.length; i++) pushVertex(indices[i]);
                    } else {
                        const vCount = rawPos.length / 3;
                        for (let i = 0; i < vCount; i++) pushVertex(i);
                    }

                    const morphTargets = [];
                    if (Array.isArray(prim.targets)) {
                        for (let tIdx = 0; tIdx < Math.min(prim.targets.length, MAX_MORPH_TARGETS); tIdx++) {
                            const tObj = prim.targets[tIdx];
                            if (tObj.POSITION === undefined) continue;
                            const mRawPos = this._readAccessor(gltf, binBuffer, tObj.POSITION);
                            const mRawNorm = tObj.NORMAL !== undefined ? this._readAccessor(gltf, binBuffer, tObj.NORMAL) : null;
                            const mPos = [];
                            const mNorm = [];
                            const pushMorphV = (vIdx) => {
                                mPos.push(mRawPos[vIdx * 3] || 0, mRawPos[vIdx * 3 + 1] || 0, mRawPos[vIdx * 3 + 2] || 0);
                                if (mRawNorm) {
                                    mNorm.push(mRawNorm[vIdx * 3] || 0, mRawNorm[vIdx * 3 + 1] || 0, mRawNorm[vIdx * 3 + 2] || 0);
                                }
                            };
                            if (indices && indices.length > 0) {
                                for (let i = 0; i < indices.length; i++) pushMorphV(indices[i]);
                            } else {
                                const vCount = rawPos.length / 3;
                                for (let i = 0; i < vCount; i++) pushMorphV(i);
                            }
                            morphTargets.push({
                                positions: new Float32Array(mPos),
                                normals: mRawNorm ? new Float32Array(mNorm) : undefined
                            });
                        }
                    }

                    const geo = new Geometry(
                        positions,
                        colors,
                        rawNorm ? normals : null,
                        rawUV ? uvs : null,
                        null,
                        rawJoints ? boneIndices : null,
                        rawWeights ? boneWeights : null,
                        morphTargets
                    );
                    const mat = this._buildMaterial(gltf, prim.material, binBuffer);
                    const mesh = rawJoints && rawWeights
                        ? new SkinnedMesh(geo, null, {
                            name: (gMesh.name || "GLTF_SkinnedMesh") + (prims.length > 1 ? "_" + pIdx : ""),
                            material: mat
                        })
                        : new Mesh(geo, {
                            name: (gMesh.name || "GLTF_Mesh") + (prims.length > 1 ? "_" + pIdx : ""),
                            material: mat
                        });
                    if (morphTargets.length > 0) {
                        mesh.morphTargetInfluences = new Array(morphTargets.length).fill(0);
                    }
                    createdForMesh.push(mesh);
                    allMeshes.push(mesh);
                }

                meshesByGltfMeshIdx[mIdx] = createdForMesh;
            }

            const nodeObjects = new Map();
            const boneByNodeIdx = new Map();

            const getOrCreateNodeObj = (nIdx) => {
                if (nodeObjects.has(nIdx)) return nodeObjects.get(nIdx);
                const gNode = gltfNodes[nIdx] || {};
                const opts = {
                    name: gNode.name || ("Node_" + nIdx),
                    position: gNode.translation ? { x: gNode.translation[0] || 0, y: gNode.translation[1] || 0, z: gNode.translation[2] || 0 } : undefined,
                    quaternion: gNode.rotation ? [...gNode.rotation] : undefined,
                    scale: gNode.scale ? { x: gNode.scale[0] || 1, y: gNode.scale[1] || 1, z: gNode.scale[2] || 1 } : undefined
                };

                let obj;
                if (gNode.mesh !== undefined && meshesByGltfMeshIdx[gNode.mesh] && meshesByGltfMeshIdx[gNode.mesh].length > 0) {
                    const primMeshes = meshesByGltfMeshIdx[gNode.mesh];
                    if (primMeshes.length === 1) {
                        obj = primMeshes[0];
                        obj.position = Object.assign({ x: 0, y: 0, z: 0 }, opts.position);
                        obj.quaternion = opts.quaternion || null;
                        obj.scale = Object.assign({ x: 1, y: 1, z: 1 }, opts.scale);
                    } else {
                        const grp = new Group(opts);
                        for (const pm of primMeshes) grp.add(pm);
                        obj = grp;
                    }
                } else {
                    obj = new Group(opts);
                }

                nodeObjects.set(nIdx, obj);
                boneByNodeIdx.set(nIdx, obj);
                return obj;
            };

            const childSet = new Set();
            for (let nIdx = 0; nIdx < gltfNodes.length; nIdx++) {
                const gNode = gltfNodes[nIdx];
                if (Array.isArray(gNode.children)) {
                    const parentObj = getOrCreateNodeObj(nIdx);
                    for (const cIdx of gNode.children) {
                        childSet.add(cIdx);
                        parentObj.add(getOrCreateNodeObj(cIdx));
                    }
                }
            }

            const skeletons = this._buildSkeletons(gltf, binBuffer, boneByNodeIdx);

            for (let nIdx = 0; nIdx < gltfNodes.length; nIdx++) {
                const gNode = gltfNodes[nIdx];
                if (gNode.skin !== undefined && skeletons[gNode.skin]) {
                    const obj = getOrCreateNodeObj(nIdx);
                    obj.traverse((child) => {
                        if (child.isMesh) {
                            child.skeleton = skeletons[gNode.skin];
                            if (typeof child.bind === "function") child.bind(skeletons[gNode.skin]);
                        }
                    });
                }
            }

            const rootGroup = new Group({ name: "GLTF_Root" });
            const gltfScene = (gltf.scenes && gltf.scenes[gltf.scene || 0]);
            if (gltfScene && Array.isArray(gltfScene.nodes)) {
                for (const rIdx of gltfScene.nodes) {
                    rootGroup.add(getOrCreateNodeObj(rIdx));
                }
            } else {
                for (let nIdx = 0; nIdx < gltfNodes.length; nIdx++) {
                    if (!childSet.has(nIdx)) rootGroup.add(getOrCreateNodeObj(nIdx));
                }
            }
            rootGroup.updateMatrixWorld(true);

            const animations = [];
            if (Array.isArray(gltf.animations)) {
                for (let aIdx = 0; aIdx < gltf.animations.length; aIdx++) {
                    const gAnim = gltf.animations[aIdx];
                    const samplers = gAnim.samplers || [];
                    const channels = gAnim.channels || [];
                    const tracks = [];
                    let maxTime = 0.001;

                    for (const ch of channels) {
                        const sampler = samplers[ch.sampler];
                        const target = ch.target || {};
                        if (!sampler || target.node === undefined || !target.path) continue;

                        const times = this._readAccessor(gltf, binBuffer, sampler.input);
                        const rawOut = this._readAccessor(gltf, binBuffer, sampler.output);
                        if (!times || times.length === 0) continue;

                        const endT = times[times.length - 1] || 0;
                        if (endT > maxTime) maxTime = endT;

                        const targetNode = boneByNodeIdx.get(target.node);
                        const targetName = targetNode ? targetNode.name : ("Node_" + target.node);

                        if (target.path === "translation") {
                            const values = [];
                            for (let i = 0; i < times.length; i++) {
                                values.push({ x: rawOut[i * 3] || 0, y: rawOut[i * 3 + 1] || 0, z: rawOut[i * 3 + 2] || 0 });
                            }
                            tracks.push({ boneName: targetName, property: "position", times, values });
                        } else if (target.path === "scale") {
                            const values = [];
                            for (let i = 0; i < times.length; i++) {
                                values.push({ x: rawOut[i * 3] !== undefined ? rawOut[i * 3] : 1, y: rawOut[i * 3 + 1] !== undefined ? rawOut[i * 3 + 1] : 1, z: rawOut[i * 3 + 2] !== undefined ? rawOut[i * 3 + 2] : 1 });
                            }
                            tracks.push({ boneName: targetName, property: "scale", times, values });
                        } else if (target.path === "rotation") {
                            const values = [];
                            for (let i = 0; i < times.length; i++) {
                                values.push([
                                    rawOut[i * 4] || 0,
                                    rawOut[i * 4 + 1] || 0,
                                    rawOut[i * 4 + 2] || 0,
                                    rawOut[i * 4 + 3] !== undefined ? rawOut[i * 4 + 3] : 1
                                ]);
                            }
                            tracks.push({ boneName: targetName, property: "quaternion", times, values });
                        }
                    }

                    animations.push(new AnimationClip(gAnim.name || ("GLTF_Anim_" + aIdx), maxTime, tracks, true));
                }
            }

            return {
                scene: rootGroup,
                meshes: allMeshes,
                geometry: allMeshes[0] ? allMeshes[0].geometry : null,
                skeletons,
                skeleton: skeletons[0] || null,
                animations,
                raw: gltf
            };
        },

        load(url, onLoad, onError) {
            fetch(url)
                .then((res) => {
                    if (!res.ok) throw new Error("glTF/GLB yüklenemedi: " + res.status);
                    return res.arrayBuffer();
                })
                .then((buf) => {
                    const bytes = new Uint8Array(buf);
                    const isGLB = bytes.length >= 4 && bytes[0] === 0x67 && bytes[1] === 0x6C && bytes[2] === 0x54 && bytes[3] === 0x46;
                    const parsed = isGLB ? this.parse(buf) : this.parse(new TextDecoder("utf-8").decode(buf));
                    if (typeof onLoad === "function") onLoad(parsed);
                })
                .catch((err) => {
                    if (typeof onError === "function") onError(err);
                    else console.error(err);
                });
        }
    };

    // ==========================================
    // SCENE, CAMERA, MESH, SKINNED MESH, INSTANCED MESH, SPRITE, LINE & POINTS
    // ==========================================
    class Scene extends Object3D {
        constructor() {
            super({ name: "Scene" });
            this.isScene = true;
            this.lights = [];
            this.ambientColor = [0.22, 0.25, 0.32];
            this.background = null;
            this.environment = null;
            this.fog = null;
        }

        add(obj) {
            if (!obj) return this;
            if (obj.type && obj.type.endsWith("Light")) {
                if (!this.lights.includes(obj)) this.lights.push(obj);
                return this;
            }
            if (obj.isSkybox) {
                this.background = obj.cubeTexture;
                if (!this.environment) this.environment = obj.cubeTexture;
                super.add(obj);
                return this;
            }
            return super.add(obj);
        }

        remove(obj) {
            this.lights = this.lights.filter((item) => item !== obj);
            return super.remove(obj);
        }
    }

    class PerspectiveCamera {
        constructor(fov = 45, aspect = 1, near = 0.1, far = 200) {
            this.fov = fov;
            this.aspect = aspect;
            this.near = near;
            this.far = far;
            this.position = { x: 0, y: 2.2, z: 6.5 };
            this.target = { x: 0, y: 0, z: 0 };
            this.rotation = { x: 0, y: 0, z: 0 };
            this.useLookAt = true;
        }

        getProjectionMatrix() {
            return Mat4.perspective((this.fov * Math.PI) / 180, this.aspect, this.near, this.far);
        }

        getViewMatrix() {
            if (this.useLookAt) {
                return Mat4.lookAt(this.position, this.target);
            }
            const rx = Mat4.rotationX(-this.rotation.x);
            const ry = Mat4.rotationY(-this.rotation.y);
            const rz = Mat4.rotationZ(-this.rotation.z);
            const t = Mat4.translation(-this.position.x, -this.position.y, -this.position.z);
            return Mat4.multiply(Mat4.multiply(rz, Mat4.multiply(rx, ry)), t);
        }
    }

    class Mesh extends Object3D {
        constructor(geometry, options = {}) {
            super(options);
            this.isMesh = true;
            this.isSkinnedMesh = false;
            this.isInstancedMesh = false;
            this.isSprite = false;
            this.isLine = false;
            this.isPoints = false;
            this.geometry = geometry;
            this.morphTargetInfluences = Array.isArray(options.morphTargetInfluences)
                ? [...options.morphTargetInfluences]
                : [];

            this.material = options.material || new MeshStandardMaterial({
                color: options.color || [1, 1, 1, 1],
                map: options.texture || null,
                normalMap: options.normalMap || null,
                roughnessMap: options.roughnessMap || null,
                aoMap: options.aoMap || null,
                envMap: options.envMap || null,
                envMapIntensity: options.envMapIntensity,
                opacity: options.opacity !== undefined ? options.opacity : 1.0
            });

            this.texture = options.texture || this.material.map || null;
            this.color = options.color || null;
            this.opacity = options.opacity !== undefined ? options.opacity : this.material.opacity;
            this.skeleton = options.skeleton || null;

            this.frustumCulled = options.frustumCulled !== undefined ? options.frustumCulled : true;
            this.castShadow = options.castShadow !== undefined ? options.castShadow : true;
            this.receiveShadow = options.receiveShadow !== undefined ? options.receiveShadow : true;
        }

        getEffectiveMaterial(sceneEnvMap = null) {
            const mat = this.material || new MeshStandardMaterial();
            const tex = this.texture || mat.map || null;
            const tint = this.color || mat.color || [1, 1, 1, 1];
            const op = this.opacity !== undefined ? this.opacity : (mat.opacity !== undefined ? mat.opacity : 1.0);
            const env = mat.envMap || sceneEnvMap || null;
            return {
                base: mat,
                isShaderMaterial: !!mat.isShaderMaterial,
                isPhysicalMaterial: !!mat.isPhysicalMaterial,
                map: tex,
                normalMap: mat.normalMap || null,
                normalScale: mat.normalScale !== undefined ? mat.normalScale : 1.0,
                roughnessMap: mat.roughnessMap || null,
                aoMap: mat.aoMap || null,
                aoMapIntensity: mat.aoMapIntensity !== undefined ? mat.aoMapIntensity : 1.0,
                envMap: env,
                envMapIntensity: mat.envMapIntensity !== undefined ? mat.envMapIntensity : 0.65,
                color: tint,
                emissive: mat.emissive || [0, 0, 0],
                emissiveIntensity: mat.emissiveIntensity !== undefined ? mat.emissiveIntensity : 1.0,
                roughness: mat.roughness !== undefined ? mat.roughness : 0.45,
                metalness: mat.metalness !== undefined ? mat.metalness : 0.15,
                specular: mat.specular !== undefined ? mat.specular : 0.65,
                shininess: mat.shininess !== undefined ? mat.shininess : 32.0,
                clearcoat: mat.clearcoat !== undefined ? mat.clearcoat : 0.0,
                clearcoatRoughness: mat.clearcoatRoughness !== undefined ? mat.clearcoatRoughness : 0.08,
                ior: mat.ior !== undefined ? mat.ior : 1.5,
                transmission: mat.transmission !== undefined ? mat.transmission : 0.0,
                thickness: mat.thickness !== undefined ? mat.thickness : 0.5,
                opacity: op,
                unlit: !!mat.unlit
            };
        }

        clone() {
            return new Mesh(this.geometry ? this.geometry.clone() : null, {
                name: this.name,
                position: { ...this.position },
                rotation: { ...this.rotation },
                quaternion: this.quaternion ? [...this.quaternion] : null,
                scale: { ...this.scale },
                morphTargetInfluences: [...this.morphTargetInfluences],
                material: this.material,
                texture: this.texture,
                color: this.color ? [...this.color] : null,
                opacity: this.opacity,
                skeleton: this.skeleton,
                visible: this.visible,
                frustumCulled: this.frustumCulled,
                castShadow: this.castShadow,
                receiveShadow: this.receiveShadow,
                userData: { ...this.userData }
            });
        }
    }

    class SkinnedMesh extends Mesh {
        constructor(geometry, skeleton = null, options = {}) {
            super(geometry, Object.assign({ name: "SkinnedMesh" }, options));
            this.isSkinnedMesh = true;
            this.bindMatrix = Mat4.identity();
            this.bindMatrixInverse = Mat4.identity();
            if (skeleton) this.bind(skeleton);
        }

        bind(skeleton, bindMatrix = null) {
            this.skeleton = skeleton;
            if (bindMatrix) {
                Mat4.copy(this.bindMatrix, bindMatrix);
            } else {
                this.updateMatrixWorld(true);
                Mat4.copy(this.bindMatrix, this.worldMatrix);
            }
            Mat4.invertInto(this.bindMatrixInverse, this.bindMatrix);
            if (this.skeleton) this.skeleton.update();
        }
    }

    class BoneHelper extends Object3D {
        constructor(skeletonOrObject, options = {}) {
            super(Object.assign({ name: "BoneHelper" }, options));
            this.isBoneHelper = true;
            this.targetSkeleton = skeletonOrObject && skeletonOrObject.skeleton
                ? skeletonOrObject.skeleton
                : skeletonOrObject;
            this.color = options.color || [0.15, 0.95, 0.55, 1.0];
            this.castShadow = false;
            this.receiveShadow = false;
            this.frustumCulled = false;
            this.geometry = new Geometry([0, 0, 0, 0, 0.1, 0], expandColorArray(this.color, 2));
        }

        buildSegmentGeometry() {
            const skel = this.targetSkeleton;
            if (!skel || !skel.bones) return null;
            const segPos = [];
            for (const bone of skel.bones) {
                if (!bone.parent || !bone.worldMatrix || !bone.parent.worldMatrix) continue;
                const p0 = { x: bone.parent.worldMatrix[12], y: bone.parent.worldMatrix[13], z: bone.parent.worldMatrix[14] };
                const p1 = { x: bone.worldMatrix[12], y: bone.worldMatrix[13], z: bone.worldMatrix[14] };
                segPos.push(p0.x, p0.y, p0.z, p1.x, p1.y, p1.z);
            }
            if (segPos.length === 0) return null;
            return new Geometry(segPos, expandColorArray(this.color, segPos.length / 3));
        }
    }

    class Line extends Object3D {
        constructor(points = [], options = {}) {
            super(options);
            this.isLine = true;
            this.isLineLoop = !!options.loop;
            this.color = options.color || [0.25, 0.85, 1.0, 1.0];
            this.opacity = options.opacity !== undefined ? options.opacity : 1.0;
            this.frustumCulled = options.frustumCulled !== undefined ? options.frustumCulled : true;
            this.setPoints(points);
        }

        setPoints(points = []) {
            const pos = [];
            const seq = this.isLineLoop && points.length > 1 ? [...points, points[0]] : points;
            for (let i = 0; i < seq.length - 1; i++) {
                const a = seq[i], b = seq[i + 1];
                pos.push(a.x || 0, a.y || 0, a.z || 0, b.x || 0, b.y || 0, b.z || 0);
            }
            if (pos.length === 0) pos.push(0, 0, 0, 0, 0, 0);
            this.geometry = new Geometry(pos, expandColorArray(this.color, pos.length / 3));
            return this;
        }
    }

    class Points extends Object3D {
        constructor(points = [], options = {}) {
            super(options);
            this.isPoints = true;
            this.color = options.color || [1.0, 0.9, 0.4, 1.0];
            this.size = options.size !== undefined ? options.size : 6.0;
            this.opacity = options.opacity !== undefined ? options.opacity : 1.0;
            this.frustumCulled = options.frustumCulled !== undefined ? options.frustumCulled : true;
            this.setPoints(points);
        }

        setPoints(points = []) {
            const pos = [];
            for (const p of points) {
                pos.push(p.x || 0, p.y || 0, p.z || 0);
            }
            if (pos.length === 0) pos.push(0, 0, 0);
            this.geometry = new Geometry(pos, expandColorArray(this.color, pos.length / 3));
            return this;
        }
    }

    class Sprite extends Object3D {
        constructor(options = {}) {
            super(options);
            this.isSprite = true;
            this.color = options.color || [1, 1, 1, 1];
            this.opacity = options.opacity !== undefined ? options.opacity : 1.0;
            this.texture = options.texture || options.map || null;
            this.sizeAttenuation = options.sizeAttenuation !== undefined ? options.sizeAttenuation : true;
            this.frustumCulled = options.frustumCulled !== undefined ? options.frustumCulled : true;
            this.castShadow = false;
            this.receiveShadow = false;

            this.geometry = new Geometry(
                [-0.5, -0.5, 0,  0.5, -0.5, 0,  0.5, 0.5, 0,  -0.5, -0.5, 0,  0.5, 0.5, 0,  -0.5, 0.5, 0],
                expandColorArray([1, 1, 1, 1], 6),
                [0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1],
                [0, 0,  1, 0,  1, 1,  0, 0,  1, 1,  0, 1]
            );
        }
    }

    class InstancedMesh extends Mesh {
        constructor(geometry, materialOrOptions = {}, count = 100) {
            const isMat = materialOrOptions instanceof Material;
            const opts = isMat ? { material: materialOrOptions } : (materialOrOptions || {});
            const actualCount = isMat ? count : (opts.count !== undefined ? opts.count : count);
            super(geometry, opts);

            this.isInstancedMesh = true;
            this.count = Math.max(1, actualCount);
            this.instanceMatrices = new Float32Array(this.count * 16);
            this.instanceColors = new Float32Array(this.count * 4);
            this._instanceDirty = true;

            for (let i = 0; i < this.count; i++) {
                this.instanceMatrices.set(Mat4.identity(), i * 16);
                this.instanceColors[i * 4] = 1;
                this.instanceColors[i * 4 + 1] = 1;
                this.instanceColors[i * 4 + 2] = 1;
                this.instanceColors[i * 4 + 3] = 1;
            }
        }

        setMatrixAt(index, matrix4) {
            if (index < 0 || index >= this.count || !matrix4) return this;
            this.instanceMatrices.set(matrix4, index * 16);
            this._instanceDirty = true;
            return this;
        }

        setColorAt(index, rgba) {
            if (index < 0 || index >= this.count || !rgba) return this;
            this.instanceColors[index * 4] = rgba[0] !== undefined ? rgba[0] : 1;
            this.instanceColors[index * 4 + 1] = rgba[1] !== undefined ? rgba[1] : 1;
            this.instanceColors[index * 4 + 2] = rgba[2] !== undefined ? rgba[2] : 1;
            this.instanceColors[index * 4 + 3] = rgba[3] !== undefined ? rgba[3] : 1;
            this._instanceDirty = true;
            return this;
        }
    }

    // ==========================================
    // 3D AUDIO (LISTENER & POSITIONAL AUDIO)
    // ==========================================
    class AudioListener extends Object3D {
        constructor(options = {}) {
            super(Object.assign({ name: "AudioListener" }, options));
            const AudioCtx = (typeof window !== "undefined" && (window.AudioContext || window.webkitAudioContext));
            this.context = AudioCtx ? new AudioCtx() : null;
        }

        resume() {
            if (this.context && this.context.state === "suspended") {
                return this.context.resume();
            }
            return Promise.resolve();
        }

        update(camera = null) {
            if (!this.context) return;
            const pos = camera && camera.position ? camera.position : this.getWorldPosition();
            const tgt = camera && camera.target ? camera.target : { x: pos.x, y: pos.y, z: pos.z - 1 };
            const fwd = Vec3.normalize(Vec3.sub(tgt, pos));
            const listener = this.context.listener;
            if (listener.positionX) {
                listener.positionX.value = pos.x;
                listener.positionY.value = pos.y;
                listener.positionZ.value = pos.z;
                listener.forwardX.value = fwd.x;
                listener.forwardY.value = fwd.y;
                listener.forwardZ.value = fwd.z;
                listener.upX.value = 0;
                listener.upY.value = 1;
                listener.upZ.value = 0;
            } else if (typeof listener.setPosition === "function") {
                listener.setPosition(pos.x, pos.y, pos.z);
                listener.setOrientation(fwd.x, fwd.y, fwd.z, 0, 1, 0);
            }
        }
    }

    class PositionalAudio extends Object3D {
        constructor(listener, options = {}) {
            super(Object.assign({ name: "PositionalAudio" }, options));
            this.listener = listener;
            this.context = listener ? listener.context : null;
            this.buffer = null;
            this.source = null;
            this.loop = !!options.loop;
            this.volume = options.volume !== undefined ? options.volume : 1.0;

            if (this.context) {
                this.gain = this.context.createGain();
                this.gain.gain.value = this.volume;

                this.panner = this.context.createPanner();
                this.panner.panningModel = "HRTF";
                this.panner.distanceModel = options.distanceModel || "inverse";
                this.panner.refDistance = options.refDistance !== undefined ? options.refDistance : 1.5;
                this.panner.maxDistance = options.maxDistance !== undefined ? options.maxDistance : 40.0;
                this.panner.rolloffFactor = options.rolloffFactor !== undefined ? options.rolloffFactor : 1.0;

                this.gain.connect(this.panner);
                this.panner.connect(this.context.destination);
            }
        }

        setBuffer(audioBuffer) {
            this.buffer = audioBuffer;
            return this;
        }

        load(url, onLoad) {
            if (!this.context) return Promise.resolve(null);
            return fetch(url)
                .then((r) => r.arrayBuffer())
                .then((buf) => this.context.decodeAudioData(buf))
                .then((decoded) => {
                    this.buffer = decoded;
                    if (typeof onLoad === "function") onLoad(decoded);
                    return decoded;
                });
        }

        play() {
            if (!this.context || !this.buffer) return this;
            this.stop();
            const src = this.context.createBufferSource();
            src.buffer = this.buffer;
            src.loop = this.loop;
            src.connect(this.gain);
            src.start(0);
            this.source = src;
            return this;
        }

        stop() {
            if (this.source) {
                try { this.source.stop(); } catch (_) {}
                this.source.disconnect();
                this.source = null;
            }
            return this;
        }

        update() {
            if (!this.panner) return;
            const wp = this.getWorldPosition();
            if (this.panner.positionX) {
                this.panner.positionX.value = wp.x;
                this.panner.positionY.value = wp.y;
                this.panner.positionZ.value = wp.z;
            } else if (typeof this.panner.setPosition === "function") {
                this.panner.setPosition(wp.x, wp.y, wp.z);
            }
            if (this.gain) this.gain.gain.value = this.volume;
        }
    }

    // ==========================================
    // RAYCASTING
    // ==========================================
    class Raycaster {
        constructor(origin = { x: 0, y: 0, z: 0 }, direction = { x: 0, y: 0, z: -1 }) {
            this.ray = {
                origin: { ...origin },
                direction: Vec3.normalize(direction)
            };
        }

        setFromCamera(ndcCoords, camera) {
            const nx = ndcCoords.x || 0;
            const ny = ndcCoords.y || 0;

            const invProj = Mat4.invert(camera.getProjectionMatrix());
            const invView = Mat4.invert(camera.getViewMatrix());

            const viewNear = Mat4.transformPoint(invProj, nx, ny, -1);
            const viewFar = Mat4.transformPoint(invProj, nx, ny, 1);

            const worldNear = Mat4.transformPoint(invView, viewNear.x, viewNear.y, viewNear.z);
            const worldFar = Mat4.transformPoint(invView, viewFar.x, viewFar.y, viewFar.z);

            this.ray.origin = worldNear;
            this.ray.direction = Vec3.normalize(Vec3.sub(worldFar, worldNear));
            return this;
        }

        _intersectRaySphere(center, radius) {
            const oc = Vec3.sub(this.ray.origin, center);
            const b = Vec3.dot(oc, this.ray.direction);
            const c = Vec3.dot(oc, oc) - radius * radius;
            const disc = b * b - c;
            if (disc < 0) return null;
            const sqrtD = Math.sqrt(disc);
            let t = -b - sqrtD;
            if (t < 0) t = -b + sqrtD;
            if (t < 0) return null;
            return t;
        }

        _intersectRayTriangle(p0, p1, p2) {
            const EPS = 1e-6;
            const e1 = Vec3.sub(p1, p0);
            const e2 = Vec3.sub(p2, p0);
            const h = Vec3.cross(this.ray.direction, e2);
            const a = Vec3.dot(e1, h);
            if (Math.abs(a) < EPS) return null;
            const f = 1.0 / a;
            const s = Vec3.sub(this.ray.origin, p0);
            const u = f * Vec3.dot(s, h);
            if (u < 0.0 || u > 1.0) return null;
            const q = Vec3.cross(s, e1);
            const v = f * Vec3.dot(this.ray.direction, q);
            if (v < 0.0 || u + v > 1.0) return null;
            const t = f * Vec3.dot(e2, q);
            if (t > EPS) {
                return {
                    distance: t,
                    point: Vec3.add(this.ray.origin, Vec3.scale(this.ray.direction, t)),
                    normal: Vec3.normalize(Vec3.cross(e1, e2))
                };
            }
            return null;
        }

        _intersectSingleTransform(obj, worldMatrix, instanceId = null) {
            const geo = obj.geometry;
            if (!geo || !geo.positions) return null;
            if (!geo.boundingRadius) geo.computeBoundingSphere();

            const bCenter = Mat4.transformPoint(worldMatrix, geo.boundingCenter.x, geo.boundingCenter.y, geo.boundingCenter.z);
            const maxScale = Math.max(
                Math.abs(obj.scale.x || 1),
                Math.abs(obj.scale.y || 1),
                Math.abs(obj.scale.z || 1)
            );
            const bRadius = (geo.boundingRadius || 0.5) * maxScale * 1.1;

            if (this._intersectRaySphere(bCenter, bRadius) === null) return null;

            let closest = null;
            const pos = geo.positions;
            for (let i = 0; i < pos.length; i += 9) {
                const a = Mat4.transformPoint(worldMatrix, pos[i], pos[i + 1], pos[i + 2]);
                const b = Mat4.transformPoint(worldMatrix, pos[i + 3], pos[i + 4], pos[i + 5]);
                const c = Mat4.transformPoint(worldMatrix, pos[i + 6], pos[i + 7], pos[i + 8]);
                const hit = this._intersectRayTriangle(a, b, c);
                if (hit && (!closest || hit.distance < closest.distance)) {
                    closest = {
                        distance: hit.distance,
                        point: hit.point,
                        normal: hit.normal,
                        object: obj,
                        instanceId
                    };
                }
            }
            return closest;
        }

        intersectObject(obj) {
            if (!obj || !obj.visible) return [];
            if (!obj.parent && typeof obj.updateMatrixWorld === "function") {
                obj.updateMatrixWorld(true);
            }
            const hits = [];

            if (obj.isSprite) {
                const wp = obj.getWorldPosition();
                const rad = Math.max(obj.scale.x || 1, obj.scale.y || 1) * 0.5;
                const t = this._intersectRaySphere(wp, rad);
                if (t !== null) {
                    hits.push({
                        distance: t,
                        point: Vec3.add(this.ray.origin, Vec3.scale(this.ray.direction, t)),
                        normal: Vec3.normalize(Vec3.sub(this.ray.origin, wp)),
                        object: obj,
                        instanceId: null
                    });
                }
            } else if (obj.isInstancedMesh) {
                const baseMat = obj.worldMatrix;
                for (let i = 0; i < obj.count; i++) {
                    const instMat = obj.instanceMatrices.subarray(i * 16, i * 16 + 16);
                    const hit = this._intersectSingleTransform(obj, Mat4.multiply(baseMat, instMat), i);
                    if (hit) hits.push(hit);
                }
            } else if (obj.isMesh && obj.geometry) {
                const hit = this._intersectSingleTransform(obj, obj.worldMatrix, null);
                if (hit) hits.push(hit);
            }

            if (Array.isArray(obj.children)) {
                for (let i = 0; i < obj.children.length; i++) {
                    hits.push(...this.intersectObject(obj.children[i]));
                }
            }
            return hits;
        }

        intersectObjects(objects) {
            const all = [];
            for (const obj of objects || []) {
                all.push(...this.intersectObject(obj));
            }
            all.sort((a, b) => a.distance - b.distance);
            return all;
        }
    }

    // ==========================================
    // PARTICLE SYSTEM
    // ==========================================
    class ParticleSystem extends Object3D {
        constructor(options = {}) {
            super(options);
            this.isParticleSystem = true;
            this.maxParticles = options.maxParticles || 250;
            this.gravity = options.gravity !== undefined ? options.gravity : -3.5;
            this.emissionRate = options.emissionRate !== undefined ? options.emissionRate : 45;
            this.lifetimeRange = options.lifetime || [0.8, 1.8];
            this.speedRange = options.speed || [1.0, 3.0];
            this.sizeRange = options.size || [0.08, 0.22];
            this.startColor = options.startColor || [1.0, 0.65, 0.15, 1.0];
            this.endColor = options.endColor || [0.95, 0.20, 0.05, 0.0];
            this.spread = options.spread !== undefined ? options.spread : 1.0;
            this.castShadow = false;
            this.receiveShadow = false;
            this.frustumCulled = false;

            this._particles = [];
            this._emitAccum = 0;

            this.geometry = new Geometry(
                [-0.5, -0.5, 0,  0.5, -0.5, 0,  0.5, 0.5, 0,  -0.5, -0.5, 0,  0.5, 0.5, 0,  -0.5, 0.5, 0],
                expandColorArray([1, 1, 1, 1], 6),
                [0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1,  0, 0, 1],
                [0, 0,  1, 0,  1, 1,  0, 0,  1, 1,  0, 1]
            );
            this.material = new MeshBasicMaterial({
                color: [1, 1, 1, 1],
                map: options.texture || null,
                opacity: 1.0
            });
        }

        _randRange(arr) {
            const min = arr[0] !== undefined ? arr[0] : 0;
            const max = arr[1] !== undefined ? arr[1] : min;
            return min + Math.random() * (max - min);
        }

        emit(count = 1) {
            const origin = this.getWorldPosition();
            for (let i = 0; i < count; i++) {
                if (this._particles.length >= this.maxParticles) {
                    this._particles.shift();
                }
                const life = this._randRange(this.lifetimeRange);
                const spd = this._randRange(this.speedRange);
                const angle = Math.random() * Math.PI * 2;
                const upSpread = (Math.random() - 0.25) * this.spread;
                const vx = Math.cos(angle) * spd * this.spread;
                const vy = Math.abs(spd * (0.7 + upSpread * 0.5));
                const vz = Math.sin(angle) * spd * this.spread;

                this._particles.push({
                    pos: { x: origin.x, y: origin.y, z: origin.z },
                    vel: { x: vx, y: vy, z: vz },
                    age: 0,
                    life: Math.max(0.05, life),
                    size: this._randRange(this.sizeRange)
                });
            }
        }

        update(dt) {
            const delta = Math.max(0, Math.min(0.1, dt || 0));
            this._emitAccum += delta * this.emissionRate;
            const toEmit = Math.floor(this._emitAccum);
            if (toEmit > 0) {
                this.emit(toEmit);
                this._emitAccum -= toEmit;
            }

            for (let i = this._particles.length - 1; i >= 0; i--) {
                const p = this._particles[i];
                p.age += delta;
                if (p.age >= p.life) {
                    this._particles.splice(i, 1);
                    continue;
                }
                p.vel.y += this.gravity * delta;
                p.pos.x += p.vel.x * delta;
                p.pos.y += p.vel.y * delta;
                p.pos.z += p.vel.z * delta;
            }
        }

        getParticles() {
            return this._particles;
        }
    }

    // ==========================================
    // BASIC PHYSICS (AABB & SPHERE COLLIDER)
    // ==========================================
    class AABB {
        constructor(min = { x: -0.5, y: -0.5, z: -0.5 }, max = { x: 0.5, y: 0.5, z: 0.5 }) {
            this.min = { x: min.x, y: min.y, z: min.z };
            this.max = { x: max.x, y: max.y, z: max.z };
        }

        static fromCenterSize(center, size) {
            return new AABB(
                { x: center.x - size.x * 0.5, y: center.y - size.y * 0.5, z: center.z - size.z * 0.5 },
                { x: center.x + size.x * 0.5, y: center.y + size.y * 0.5, z: center.z + size.z * 0.5 }
            );
        }

        intersects(other) {
            return (
                this.min.x <= other.max.x && this.max.x >= other.min.x &&
                this.min.y <= other.max.y && this.max.y >= other.min.y &&
                this.min.z <= other.max.z && this.max.z >= other.min.z
            );
        }
    }

    class SphereCollider {
        constructor(center = { x: 0, y: 0, z: 0 }, radius = 0.5) {
            this.center = { x: center.x, y: center.y, z: center.z };
            this.radius = radius;
        }

        intersectsSphere(other) {
            const dist = Vec3.length(Vec3.sub(this.center, other.center));
            return dist <= this.radius + other.radius;
        }

        intersectsAABB(box) {
            const closest = Vec3.clamp(this.center, box.min, box.max);
            const distSq = Vec3.lengthSq(Vec3.sub(this.center, closest));
            return distSq <= this.radius * this.radius;
        }
    }

    class RigidBody {
        constructor(mesh, options = {}) {
            this.mesh = mesh;
            this.shape = options.shape || "box";
            this.size = Object.assign({ x: 1, y: 1, z: 1 }, options.size);
            this.radius = options.radius !== undefined ? options.radius : 0.5;
            this.velocity = Object.assign({ x: 0, y: 0, z: 0 }, options.velocity);
            this.mass = options.mass !== undefined ? options.mass : 1.0;
            this.restitution = options.restitution !== undefined ? options.restitution : 0.25;
            this.friction = options.friction !== undefined ? options.friction : 0.92;
            this.useGravity = options.useGravity !== undefined ? options.useGravity : true;
            this.isStatic = !!options.isStatic;
        }

        getAABB() {
            const p = this.mesh.position;
            const s = {
                x: this.size.x * (this.mesh.scale.x || 1),
                y: this.size.y * (this.mesh.scale.y || 1),
                z: this.size.z * (this.mesh.scale.z || 1)
            };
            return AABB.fromCenterSize(p, s);
        }

        getSphere() {
            const maxScale = Math.max(this.mesh.scale.x || 1, this.mesh.scale.y || 1, this.mesh.scale.z || 1);
            return new SphereCollider(this.mesh.position, this.radius * maxScale);
        }
    }

    class PhysicsWorld {
        constructor(options = {}) {
            this.gravity = options.gravity !== undefined ? options.gravity : -9.81;
            this.groundY = options.groundY !== undefined ? options.groundY : null;
            this.bodies = [];
        }

        addBody(body) {
            if (body && !this.bodies.includes(body)) this.bodies.push(body);
            return body;
        }

        removeBody(body) {
            this.bodies = this.bodies.filter((b) => b !== body);
        }

        _resolvePair(a, b) {
            if (a.isStatic && b.isStatic) return;

            if (a.shape === "box" && b.shape === "box") {
                const boxA = a.getAABB(), boxB = b.getAABB();
                if (!boxA.intersects(boxB)) return;

                const overlapX = Math.min(boxA.max.x, boxB.max.x) - Math.max(boxA.min.x, boxB.min.x);
                const overlapY = Math.min(boxA.max.y, boxB.max.y) - Math.max(boxA.min.y, boxB.min.y);
                const overlapZ = Math.min(boxA.max.z, boxB.max.z) - Math.max(boxA.min.z, boxB.min.z);

                let nx = 0, ny = 0, nz = 0, pen = 0;
                if (overlapX <= overlapY && overlapX <= overlapZ) {
                    pen = overlapX;
                    nx = a.mesh.position.x < b.mesh.position.x ? -1 : 1;
                } else if (overlapY <= overlapX && overlapY <= overlapZ) {
                    pen = overlapY;
                    ny = a.mesh.position.y < b.mesh.position.y ? -1 : 1;
                } else {
                    pen = overlapZ;
                    nz = a.mesh.position.z < b.mesh.position.z ? -1 : 1;
                }

                this._applySeparationAndImpulse(a, b, { x: nx, y: ny, z: nz }, pen);
            } else if (a.shape === "sphere" && b.shape === "sphere") {
                const sA = a.getSphere(), sB = b.getSphere();
                const delta = Vec3.sub(sB.center, sA.center);
                const dist = Vec3.length(delta);
                const minDist = sA.radius + sB.radius;
                if (dist >= minDist) return;

                const normal = dist > 1e-5 ? Vec3.scale(delta, 1 / dist) : { x: 0, y: 1, z: 0 };
                const pen = minDist - dist;
                this._applySeparationAndImpulse(a, b, normal, pen);
            } else {
                const sphereBody = a.shape === "sphere" ? a : b;
                const boxBody = a.shape === "box" ? a : b;
                const sp = sphereBody.getSphere();
                const bx = boxBody.getAABB();
                const closest = Vec3.clamp(sp.center, bx.min, bx.max);
                const diff = Vec3.sub(sp.center, closest);
                const distSq = Vec3.lengthSq(diff);
                if (distSq > sp.radius * sp.radius) return;

                const dist = Math.sqrt(distSq);
                let normal = dist > 1e-5 ? Vec3.scale(diff, 1 / dist) : { x: 0, y: 1, z: 0 };
                if (sphereBody === b) normal = Vec3.scale(normal, -1);
                const pen = Math.max(0.001, sp.radius - dist);
                this._applySeparationAndImpulse(sphereBody, boxBody, normal, pen);
            }
        }

        _applySeparationAndImpulse(a, b, normal, penetration) {
            const invMassA = a.isStatic ? 0 : 1 / Math.max(0.01, a.mass);
            const invMassB = b.isStatic ? 0 : 1 / Math.max(0.01, b.mass);
            const totalInv = invMassA + invMassB;
            if (totalInv <= 0) return;

            const corr = penetration / totalInv;
            a.mesh.position.x -= normal.x * corr * invMassA;
            a.mesh.position.y -= normal.y * corr * invMassA;
            a.mesh.position.z -= normal.z * corr * invMassA;

            b.mesh.position.x += normal.x * corr * invMassB;
            b.mesh.position.y += normal.y * corr * invMassB;
            b.mesh.position.z += normal.z * corr * invMassB;

            const relVel = Vec3.sub(b.velocity, a.velocity);
            const velAlongNormal = Vec3.dot(relVel, normal);
            if (velAlongNormal > 0) return;

            const e = Math.min(a.restitution, b.restitution);
            const j = (-(1 + e) * velAlongNormal) / totalInv;
            const impulse = Vec3.scale(normal, j);

            if (!a.isStatic) {
                a.velocity.x -= impulse.x * invMassA;
                a.velocity.y -= impulse.y * invMassA;
                a.velocity.z -= impulse.z * invMassA;
            }
            if (!b.isStatic) {
                b.velocity.x += impulse.x * invMassB;
                b.velocity.y += impulse.y * invMassB;
                b.velocity.z += impulse.z * invMassB;
            }
        }

        step(dt) {
            const delta = Math.max(0, Math.min(0.05, dt || 0));
            for (const body of this.bodies) {
                if (body.isStatic) continue;
                if (body.useGravity) {
                    body.velocity.y += this.gravity * delta;
                }
                body.mesh.position.x += body.velocity.x * delta;
                body.mesh.position.y += body.velocity.y * delta;
                body.mesh.position.z += body.velocity.z * delta;

                if (this.groundY !== null) {
                    const halfH = body.shape === "sphere"
                        ? body.radius * (body.mesh.scale.y || 1)
                        : body.size.y * 0.5 * (body.mesh.scale.y || 1);
                    if (body.mesh.position.y - halfH < this.groundY) {
                        body.mesh.position.y = this.groundY + halfH;
                        if (body.velocity.y < 0) {
                            body.velocity.y = -body.velocity.y * body.restitution;
                            if (Math.abs(body.velocity.y) < 0.15) body.velocity.y = 0;
                        }
                        body.velocity.x *= body.friction;
                        body.velocity.z *= body.friction;
                    }
                }
            }

            for (let i = 0; i < this.bodies.length; i++) {
                for (let j = i + 1; j < this.bodies.length; j++) {
                    this._resolvePair(this.bodies[i], this.bodies[j]);
                }
            }
        }
    }

    // ==========================================
    // ORBIT CONTROLS
    // ==========================================
    class OrbitControls {
        constructor(camera, domElement, options = {}) {
            this.camera = camera;
            this.domElement = domElement;
            this.target = options.target ? { ...options.target } : { ...camera.target };
            this.enableDamping = options.enableDamping !== undefined ? options.enableDamping : true;
            this.dampingFactor = options.dampingFactor || 0.08;
            this.rotateSpeed = options.rotateSpeed || 0.007;
            this.zoomSpeed = options.zoomSpeed || 0.004;
            this.panSpeed = options.panSpeed || 0.005;
            this.minDistance = options.minDistance || 1.2;
            this.maxDistance = options.maxDistance || 65;
            this.minPolarAngle = options.minPolarAngle || 0.08;
            this.maxPolarAngle = options.maxPolarAngle || Math.PI - 0.08;

            const offset = Vec3.sub(camera.position, this.target);
            this.radius = Math.max(this.minDistance, Math.min(this.maxDistance, Vec3.length(offset) || 6));
            this.theta = Math.atan2(offset.x, offset.z);
            this.phi = Math.acos(Math.max(-1, Math.min(1, offset.y / (Vec3.length(offset) || 1))));

            this._targetRadius = this.radius;
            this._targetTheta = this.theta;
            this._targetPhi = this.phi;
            this._targetPan = { ...this.target };

            this._mode = null;
            this._lastPos = { x: 0, y: 0 };
            this._lastPinchDist = 0;

            this._bindEvents();
            this.update();
        }

        _bindEvents() {
            const el = this.domElement;
            if (!el) return;

            el.addEventListener("contextmenu", (e) => e.preventDefault());
            el.addEventListener("pointerdown", (e) => {
                this._lastPos = { x: e.clientX, y: e.clientY };
                this._mode = (e.button === 2 || e.shiftKey) ? "pan" : "rotate";
            });

            window.addEventListener("pointermove", (e) => {
                if (!this._mode || this._mode === "pinch") return;
                const dx = e.clientX - this._lastPos.x;
                const dy = e.clientY - this._lastPos.y;
                this._lastPos = { x: e.clientX, y: e.clientY };

                if (this._mode === "rotate") {
                    this._targetTheta -= dx * this.rotateSpeed;
                    this._targetPhi = Math.max(this.minPolarAngle, Math.min(this.maxPolarAngle, this._targetPhi - dy * this.rotateSpeed));
                } else if (this._mode === "pan") {
                    const forward = Vec3.normalize(Vec3.sub(this._targetPan, this.camera.position));
                    const right = Vec3.normalize(Vec3.cross(forward, { x: 0, y: 1, z: 0 }));
                    const up = Vec3.normalize(Vec3.cross(right, forward));
                    const scale = this._targetRadius * this.panSpeed;
                    this._targetPan = Vec3.add(this._targetPan, Vec3.add(Vec3.scale(right, -dx * scale), Vec3.scale(up, dy * scale)));
                }
            });

            window.addEventListener("pointerup", () => {
                if (this._mode !== "pinch") this._mode = null;
            });

            el.addEventListener("wheel", (e) => {
                e.preventDefault();
                this._targetRadius = Math.max(this.minDistance, Math.min(this.maxDistance, this._targetRadius * (1 + e.deltaY * this.zoomSpeed * 0.25)));
            }, { passive: false });

            el.addEventListener("touchstart", (e) => {
                if (e.touches.length === 2) {
                    this._mode = "pinch";
                    const dx = e.touches[0].clientX - e.touches[1].clientX;
                    const dy = e.touches[0].clientY - e.touches[1].clientY;
                    this._lastPinchDist = Math.hypot(dx, dy);
                } else if (e.touches.length === 1) {
                    this._mode = "rotate";
                    this._lastPos = { x: e.touches[0].clientX, y: e.touches[0].clientY };
                }
            }, { passive: true });

            el.addEventListener("touchmove", (e) => {
                if (e.touches.length === 2 && this._mode === "pinch") {
                    const dx = e.touches[0].clientX - e.touches[1].clientX;
                    const dy = e.touches[0].clientY - e.touches[1].clientY;
                    const dist = Math.hypot(dx, dy);
                    if (this._lastPinchDist > 0) {
                        const factor = this._lastPinchDist / dist;
                        this._targetRadius = Math.max(this.minDistance, Math.min(this.maxDistance, this._targetRadius * factor));
                    }
                    this._lastPinchDist = dist;
                } else if (e.touches.length === 1 && this._mode === "rotate") {
                    const dx = e.touches[0].clientX - this._lastPos.x;
                    const dy = e.touches[0].clientY - this._lastPos.y;
                    this._lastPos = { x: e.touches[0].clientX, y: e.touches[0].clientY };
                    this._targetTheta -= dx * this.rotateSpeed * 1.25;
                    this._targetPhi = Math.max(this.minPolarAngle, Math.min(this.maxPolarAngle, this._targetPhi - dy * this.rotateSpeed * 1.25));
                }
            }, { passive: true });

            el.addEventListener("touchend", () => {
                this._mode = null;
            });
        }

        update() {
            const alpha = this.enableDamping ? this.dampingFactor : 1.0;
            this.radius += (this._targetRadius - this.radius) * alpha;
            this.theta += (this._targetTheta - this.theta) * alpha;
            this.phi += (this._targetPhi - this.phi) * alpha;
            this.target.x += (this._targetPan.x - this.target.x) * alpha;
            this.target.y += (this._targetPan.y - this.target.y) * alpha;
            this.target.z += (this._targetPan.z - this.target.z) * alpha;

            const sinPhi = Math.sin(this.phi);
            this.camera.position.x = this.target.x + this.radius * sinPhi * Math.sin(this.theta);
            this.camera.position.y = this.target.y + this.radius * Math.cos(this.phi);
            this.camera.position.z = this.target.z + this.radius * sinPhi * Math.cos(this.theta);
            this.camera.target = { ...this.target };
            this.camera.useLookAt = true;
        }
    }

    // ==========================================
    // POST-PROCESSING (SSAO + BLOOM + VIGNETTE + ACES TONEMAPPING + FXAA)
    // ==========================================
    class PostPass {
        constructor(name, fragmentShaderSource, uniforms = {}) {
            this.name = name;
            this.fragmentShaderSource = fragmentShaderSource;
            this.uniforms = uniforms;
            this.enabled = true;
            this.program = null;
            this._gl = null;
        }

        dispose() {
            if (this.program && this._gl) {
                this._gl.deleteProgram(this.program);
            }
            this.program = null;
        }
    }

    class BloomPass extends PostPass {
        constructor(options = {}) {
            super("BloomPass", `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSceneTex;
                uniform sampler2D uBloomTex;
                uniform vec2 uTexelSize;
                uniform float uThreshold;
                uniform float uStrength;

                vec3 sampleBright(vec2 uv) {
                    vec3 c = texture2D(uSceneTex, clamp(uv, 0.001, 0.999)).rgb;
                    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
                    return c * max(0.0, (lum - uThreshold) / max(0.001, 1.0 - uThreshold));
                }

                void main() {
                    vec3 baseCol = texture2D(uSceneTex, vUV).rgb;
                    vec3 mipCol = texture2D(uBloomTex, vUV).rgb;

                    vec3 blur = vec3(0.0);
                    vec2 o = uTexelSize * 2.0;
                    blur += sampleBright(vUV + vec2(-o.x, -o.y)) * 0.0625;
                    blur += sampleBright(vUV + vec2( 0.0, -o.y)) * 0.125;
                    blur += sampleBright(vUV + vec2( o.x, -o.y)) * 0.0625;
                    blur += sampleBright(vUV + vec2(-o.x,  0.0)) * 0.125;
                    blur += sampleBright(vUV) * 0.25;
                    blur += sampleBright(vUV + vec2( o.x,  0.0)) * 0.125;
                    blur += sampleBright(vUV + vec2(-o.x,  o.y)) * 0.0625;
                    blur += sampleBright(vUV + vec2( 0.0,  o.y)) * 0.125;
                    blur += sampleBright(vUV + vec2( o.x,  o.y)) * 0.0625;

                    vec3 bloomCombined = mix(blur, mipCol, 0.65);
                    gl_FragColor = vec4(baseCol + bloomCombined * uStrength, 1.0);
                }
            `, {
                uThreshold: options.threshold !== undefined ? options.threshold : 0.65,
                uStrength: options.strength !== undefined ? options.strength : 0.45
            });
            this.usesBloomMipChain = true;
        }
    }

    class VignettePass extends PostPass {
        constructor(options = {}) {
            super("VignettePass", `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSceneTex;
                uniform float uOffset;
                uniform float uDarkness;

                void main() {
                    vec4 tex = texture2D(uSceneTex, vUV);
                    vec2 uv = (vUV - 0.5) * 2.0;
                    float dist = length(uv);
                    float vig = smoothstep(uOffset + 0.6, uOffset, dist);
                    vec3 col = mix(tex.rgb * (1.0 - uDarkness), tex.rgb, vig);
                    gl_FragColor = vec4(col, tex.a);
                }
            `, {
                uOffset: options.offset !== undefined ? options.offset : 0.65,
                uDarkness: options.darkness !== undefined ? options.darkness : 0.35
            });
        }
    }

    class ToneMappingPass extends PostPass {
        constructor(options = {}) {
            const mode = options.mode === "aces" ? "aces" : "reinhard";
            super("ToneMappingPass", `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSceneTex;
                uniform float uExposure;

                vec3 acesFilm(vec3 x) {
                    float a = 2.51;
                    float b = 0.03;
                    float c = 2.43;
                    float d = 0.59;
                    float e = 0.14;
                    return clamp((x * (a * x + b)) / (x * (c * x + d) + e), 0.0, 1.0);
                }

                void main() {
                    vec4 tex = texture2D(uSceneTex, vUV);
                    vec3 hdr = tex.rgb * uExposure;
                    vec3 mapped = ${mode === "aces"
                        ? "acesFilm(hdr)"
                        : "(vec3(1.0) - exp(-hdr))"};
                    mapped = pow(max(mapped, vec3(0.0)), vec3(1.0 / 2.2));
                    gl_FragColor = vec4(mapped, tex.a);
                }
            `, {
                uExposure: options.exposure !== undefined ? options.exposure : 1.15
            });
            this.mode = mode;
        }
    }

    class FXAAPass extends PostPass {
        constructor(options = {}) {
            super("FXAAPass", `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSceneTex;
                uniform vec2 uTexelSize;
                uniform float uReduceMul;
                uniform float uSpanMax;

                float lum(vec3 c) {
                    return dot(c, vec3(0.299, 0.587, 0.114));
                }

                void main() {
                    vec3 rgbNW = texture2D(uSceneTex, clamp(vUV + vec2(-1.0, -1.0) * uTexelSize, 0.0, 1.0)).rgb;
                    vec3 rgbNE = texture2D(uSceneTex, clamp(vUV + vec2( 1.0, -1.0) * uTexelSize, 0.0, 1.0)).rgb;
                    vec3 rgbSW = texture2D(uSceneTex, clamp(vUV + vec2(-1.0,  1.0) * uTexelSize, 0.0, 1.0)).rgb;
                    vec3 rgbSE = texture2D(uSceneTex, clamp(vUV + vec2( 1.0,  1.0) * uTexelSize, 0.0, 1.0)).rgb;
                    vec3 rgbM  = texture2D(uSceneTex, clamp(vUV, 0.0, 1.0)).rgb;

                    float lNW = lum(rgbNW), lNE = lum(rgbNE), lSW = lum(rgbSW), lSE = lum(rgbSE), lM = lum(rgbM);
                    float lMin = min(lM, min(min(lNW, lNE), min(lSW, lSE)));
                    float lMax = max(lM, max(max(lNW, lNE), max(lSW, lSE)));

                    vec2 dir;
                    dir.x = -((lNW + lNE) - (lSW + lSE));
                    dir.y =  ((lNW + lSW) - (lNE + lSE));

                    float dirReduce = max((lNW + lNE + lSW + lSE) * (0.25 * uReduceMul), 1.0 / 128.0);
                    float rcpDirMin = 1.0 / (min(abs(dir.x), abs(dir.y)) + dirReduce);
                    dir = clamp(dir * rcpDirMin, vec2(-uSpanMax), vec2(uSpanMax)) * uTexelSize;

                    vec3 rgbA = 0.5 * (
                        texture2D(uSceneTex, clamp(vUV + dir * (1.0 / 3.0 - 0.5), 0.0, 1.0)).rgb +
                        texture2D(uSceneTex, clamp(vUV + dir * (2.0 / 3.0 - 0.5), 0.0, 1.0)).rgb
                    );
                    vec3 rgbB = rgbA * 0.5 + 0.25 * (
                        texture2D(uSceneTex, clamp(vUV + dir * -0.5, 0.0, 1.0)).rgb +
                        texture2D(uSceneTex, clamp(vUV + dir *  0.5, 0.0, 1.0)).rgb
                    );
                    float lB = lum(rgbB);
                    gl_FragColor = vec4((lB < lMin || lB > lMax) ? rgbA : rgbB, 1.0);
                }
            `, {
                uReduceMul: options.reduceMul !== undefined ? options.reduceMul : 1.0 / 8.0,
                uSpanMax: options.spanMax !== undefined ? options.spanMax : 8.0
            });
        }
    }

    class SSAOPass extends PostPass {
        constructor(options = {}) {
            super("SSAOPass", `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSceneTex;
                uniform sampler2D uDepthNormalTex;
                uniform vec2 uTexelSize;
                uniform float uRadius;
                uniform float uIntensity;
                uniform float uBias;

                vec3 unpackNormal(vec2 enc) {
                    vec3 n = vec3(enc * 2.0 - 1.0, 0.0);
                    n.z = sqrt(max(0.0, 1.0 - dot(n.xy, n.xy)));
                    return normalize(n);
                }

                void main() {
                    vec4 baseTex = texture2D(uSceneTex, vUV);
                    vec4 dn = texture2D(uDepthNormalTex, vUV);
                    float centerDepth = dn.r;
                    vec3 centerNormal = unpackNormal(dn.gb);

                    float occ = 0.0;
                    int validSamples = 0;

                    vec2 kernel[12];
                    kernel[0]  = vec2( 1.0,  0.0) * 0.35;
                    kernel[1]  = vec2(-1.0,  0.0) * 0.35;
                    kernel[2]  = vec2( 0.0,  1.0) * 0.35;
                    kernel[3]  = vec2( 0.0, -1.0) * 0.35;
                    kernel[4]  = vec2( 0.707,  0.707) * 0.7;
                    kernel[5]  = vec2(-0.707,  0.707) * 0.7;
                    kernel[6]  = vec2( 0.707, -0.707) * 0.7;
                    kernel[7]  = vec2(-0.707, -0.707) * 0.7;
                    kernel[8]  = vec2( 0.5,   0.866) * 1.0;
                    kernel[9]  = vec2(-0.866, 0.5)   * 1.0;
                    kernel[10] = vec2(-0.5,  -0.866) * 1.0;
                    kernel[11] = vec2( 0.866,-0.5)   * 1.0;

                    for (int i = 0; i < 12; i++) {
                        vec2 sampleUV = clamp(vUV + kernel[i] * uTexelSize * uRadius * 4.0, 0.001, 0.999);
                        vec4 sDN = texture2D(uDepthNormalTex, sampleUV);
                        float sampleDepth = sDN.r;
                        vec3 sampleNormal = unpackNormal(sDN.gb);

                        float depthDiff = centerDepth - sampleDepth;
                        float rangeCheck = smoothstep(0.0, 1.0, 0.12 / max(abs(depthDiff), 0.001));
                        float normalAlign = max(0.0, dot(centerNormal, sampleNormal));

                        if (depthDiff > uBias && depthDiff < 0.18) {
                            occ += rangeCheck * (0.35 + 0.65 * normalAlign);
                            validSamples++;
                        }
                    }

                    float aoFactor = (validSamples > 0) ? clamp(1.0 - (occ / 12.0) * uIntensity * 2.2, 0.25, 1.0) : 1.0;
                    gl_FragColor = vec4(baseTex.rgb * aoFactor, baseTex.a);
                }
            `, {
                uRadius: options.radius !== undefined ? options.radius : 3.0,
                uIntensity: options.intensity !== undefined ? options.intensity : 0.75,
                uBias: options.bias !== undefined ? options.bias : 0.0025
            });
            this.usesDepthNormal = true;
        }
    }

    class EffectComposer {
        constructor(renderer) {
            this.renderer = renderer;
            this.gl = renderer.gl;
            this.passes = [];
            this._initQuad();
            this._initTargets(renderer.canvas.width || 1, renderer.canvas.height || 1);
            this._initBloomMipChain(renderer.canvas.width || 1, renderer.canvas.height || 1);
        }

        addPass(pass) {
            this.passes.push(pass);
            return this;
        }

        _initQuad() {
            const gl = this.gl;
            this._quadBuf = gl.createBuffer();
            gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuf);
            gl.bufferData(gl.ARRAY_BUFFER, new Float32Array([
                -1, -1,  0, 0,
                 1, -1,  1, 0,
                 1,  1,  1, 1,
                -1, -1,  0, 0,
                 1,  1,  1, 1,
                -1,  1,  0, 1
            ]), gl.STATIC_DRAW);

            this._quadVS = `
                attribute vec2 aQuadPos;
                attribute vec2 aQuadUV;
                varying vec2 vUV;
                void main() {
                    vUV = aQuadUV;
                    gl_Position = vec4(aQuadPos, 0.0, 1.0);
                }
            `;

            this._downsampleFS = `
                precision mediump float;
                varying vec2 vUV;
                uniform sampler2D uSrcTex;
                uniform vec2 uTexelSize;
                uniform float uThreshold;
                uniform float uUseThreshold;

                vec3 filt(vec3 c) {
                    if (uUseThreshold < 0.5) return c;
                    float lum = dot(c, vec3(0.2126, 0.7152, 0.0722));
                    return c * max(0.0, (lum - uThreshold) / max(0.001, 1.0 - uThreshold));
                }

                void main() {
                    vec3 a = filt(texture2D(uSrcTex, clamp(vUV + vec2(-1.0, -1.0) * uTexelSize, 0.001, 0.999)).rgb);
                    vec3 b = filt(texture2D(uSrcTex, clamp(vUV + vec2( 1.0, -1.0) * uTexelSize, 0.001, 0.999)).rgb);
                    vec3 c = filt(texture2D(uSrcTex, clamp(vUV + vec2(-1.0,  1.0) * uTexelSize, 0.001, 0.999)).rgb);
                    vec3 d = filt(texture2D(uSrcTex, clamp(vUV + vec2( 1.0,  1.0) * uTexelSize, 0.001, 0.999)).rgb);
                    gl_FragColor = vec4((a + b + c + d) * 0.25, 1.0);
                }
            `;

            const dsVS = gl.createShader(gl.VERTEX_SHADER);
            gl.shaderSource(dsVS, this._quadVS);
            gl.compileShader(dsVS);
            const dsFS = gl.createShader(gl.FRAGMENT_SHADER);
            gl.shaderSource(dsFS, this._downsampleFS);
            gl.compileShader(dsFS);
            this._downsampleProg = gl.createProgram();
            gl.attachShader(this._downsampleProg, dsVS);
            gl.attachShader(this._downsampleProg, dsFS);
            gl.linkProgram(this._downsampleProg);
        }

        _createTarget(w, h) {
            const gl = this.gl;
            const fb = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, fb);

            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

            const rb = gl.createRenderbuffer();
            gl.bindRenderbuffer(gl.RENDERBUFFER, rb);
            gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, w, h);

            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
            gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, rb);

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return { fb, tex, rb, width: w, height: h };
        }

        _createColorOnlyTarget(w, h) {
            const gl = this.gl;
            const fb = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, fb);
            const tex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, tex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, w, h, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);
            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, tex, 0);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return { fb, tex, width: w, height: h };
        }

        _initTargets(w, h) {
            const width = Math.max(1, w);
            const height = Math.max(1, h);
            this._disposeTargets();
            this._rtA = this._createTarget(width, height);
            this._rtB = this._createTarget(width, height);
        }

        _initBloomMipChain(w, h) {
            for (const m of this._bloomMips || []) {
                this.gl.deleteFramebuffer(m.fb);
                this.gl.deleteTexture(m.tex);
            }
            this._bloomMips = [];
            let mw = Math.max(1, Math.floor(w / 2));
            let mh = Math.max(1, Math.floor(h / 2));
            for (let i = 0; i < 4; i++) {
                this._bloomMips.push(this._createColorOnlyTarget(mw, mh));
                mw = Math.max(1, Math.floor(mw / 2));
                mh = Math.max(1, Math.floor(mh / 2));
            }
        }

        _disposeTargets() {
            const gl = this.gl;
            for (const rt of [this._rtA, this._rtB]) {
                if (!rt) continue;
                if (rt.fb) gl.deleteFramebuffer(rt.fb);
                if (rt.tex) gl.deleteTexture(rt.tex);
                if (rt.rb) gl.deleteRenderbuffer(rt.rb);
            }
        }

        setSize(w, h) {
            const width = Math.max(1, w);
            const height = Math.max(1, h);
            if (this._rtA && (this._rtA.width !== width || this._rtA.height !== height)) {
                this._initTargets(width, height);
                this._initBloomMipChain(width, height);
            }
        }

        _compilePassProgram(pass) {
            const gl = this.gl;
            pass._gl = gl;
            if (pass.program) return pass.program;
            const vs = gl.createShader(gl.VERTEX_SHADER);
            gl.shaderSource(vs, this._quadVS);
            gl.compileShader(vs);

            const fs = gl.createShader(gl.FRAGMENT_SHADER);
            gl.shaderSource(fs, pass.fragmentShaderSource);
            gl.compileShader(fs);

            const prog = gl.createProgram();
            gl.attachShader(prog, vs);
            gl.attachShader(prog, fs);
            gl.linkProgram(prog);
            pass.program = prog;
            return prog;
        }

        _buildBloomMipChain(sceneTex, threshold) {
            const gl = this.gl;
            if (!this._bloomMips || this._bloomMips.length === 0) return null;
            gl.useProgram(this._downsampleProg);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuf);
            const posLoc = gl.getAttribLocation(this._downsampleProg, "aQuadPos");
            const uvLoc = gl.getAttribLocation(this._downsampleProg, "aQuadUV");
            if (posLoc >= 0) {
                gl.enableVertexAttribArray(posLoc);
                gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
            }
            if (uvLoc >= 0) {
                gl.enableVertexAttribArray(uvLoc);
                gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);
            }

            let srcTex = sceneTex;
            let srcW = this._rtA.width;
            let srcH = this._rtA.height;

            for (let i = 0; i < this._bloomMips.length; i++) {
                const mip = this._bloomMips[i];
                gl.bindFramebuffer(gl.FRAMEBUFFER, mip.fb);
                gl.viewport(0, 0, mip.width, mip.height);
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, srcTex);

                const uSrc = gl.getUniformLocation(this._downsampleProg, "uSrcTex");
                const uTexel = gl.getUniformLocation(this._downsampleProg, "uTexelSize");
                const uThresh = gl.getUniformLocation(this._downsampleProg, "uThreshold");
                const uUseThresh = gl.getUniformLocation(this._downsampleProg, "uUseThreshold");
                if (uSrc) gl.uniform1i(uSrc, 0);
                if (uTexel) gl.uniform2f(uTexel, 1.0 / srcW, 1.0 / srcH);
                if (uThresh) gl.uniform1f(uThresh, threshold);
                if (uUseThresh) gl.uniform1f(uUseThresh, i === 0 ? 1.0 : 0.0);

                gl.drawArrays(gl.TRIANGLES, 0, 6);
                srcTex = mip.tex;
                srcW = mip.width;
                srcH = mip.height;
            }
            return this._bloomMips[this._bloomMips.length - 1].tex;
        }

        render(scene, camera) {
            const gl = this.gl;
            const activePasses = this.passes.filter((p) => p && p.enabled);
            if (activePasses.length === 0) {
                gl.bindFramebuffer(gl.FRAMEBUFFER, null);
                this.renderer._renderSceneDirect(scene, camera);
                return;
            }

            this.setSize(this.renderer.canvas.width, this.renderer.canvas.height);
            this.renderer._renderShadowMap(scene);

            const hasSSAO = activePasses.some((p) => p.usesDepthNormal);
            const depthNormalTex = hasSSAO
                ? this.renderer._renderDepthNormalPass(scene, camera, this._rtA.width, this._rtA.height)
                : null;

            gl.bindFramebuffer(gl.FRAMEBUFFER, this._rtA.fb);
            gl.viewport(0, 0, this._rtA.width, this._rtA.height);
            this.renderer._renderSceneDirect(scene, camera, true);

            const hasBloom = activePasses.some((p) => p.usesBloomMipChain);
            const bloomPassObj = activePasses.find((p) => p.usesBloomMipChain);
            const bloomMipTex = hasBloom
                ? this._buildBloomMipChain(this._rtA.tex, bloomPassObj.uniforms.uThreshold || 0.65)
                : null;

            let readTex = this._rtA.tex;
            let writeRT = this._rtB;
            gl.disable(gl.DEPTH_TEST);

            for (let i = 0; i < activePasses.length; i++) {
                const pass = activePasses[i];
                const isLast = i === activePasses.length - 1;
                const prog = this._compilePassProgram(pass);

                gl.bindFramebuffer(gl.FRAMEBUFFER, isLast ? null : writeRT.fb);
                gl.viewport(0, 0, this.renderer.canvas.width, this.renderer.canvas.height);
                gl.useProgram(prog);

                gl.bindBuffer(gl.ARRAY_BUFFER, this._quadBuf);
                const posLoc = gl.getAttribLocation(prog, "aQuadPos");
                const uvLoc = gl.getAttribLocation(prog, "aQuadUV");
                if (posLoc >= 0) {
                    gl.enableVertexAttribArray(posLoc);
                    gl.vertexAttribPointer(posLoc, 2, gl.FLOAT, false, 16, 0);
                }
                if (uvLoc >= 0) {
                    gl.enableVertexAttribArray(uvLoc);
                    gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 16, 8);
                }

                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, readTex);
                const texLoc = gl.getUniformLocation(prog, "uSceneTex");
                if (texLoc) gl.uniform1i(texLoc, 0);

                if (pass.usesDepthNormal && depthNormalTex) {
                    gl.activeTexture(gl.TEXTURE1);
                    gl.bindTexture(gl.TEXTURE_2D, depthNormalTex);
                    const dnLoc = gl.getUniformLocation(prog, "uDepthNormalTex");
                    if (dnLoc) gl.uniform1i(dnLoc, 1);
                }

                if (pass.usesBloomMipChain && bloomMipTex) {
                    gl.activeTexture(gl.TEXTURE2);
                    gl.bindTexture(gl.TEXTURE_2D, bloomMipTex);
                    const bmLoc = gl.getUniformLocation(prog, "uBloomTex");
                    if (bmLoc) gl.uniform1i(bmLoc, 2);
                }

                const texelLoc = gl.getUniformLocation(prog, "uTexelSize");
                if (texelLoc) gl.uniform2f(texelLoc, 1.0 / this._rtA.width, 1.0 / this._rtA.height);

                for (const key in pass.uniforms) {
                    const loc = gl.getUniformLocation(prog, key);
                    if (!loc) continue;
                    const val = pass.uniforms[key];
                    if (typeof val === "number") gl.uniform1f(loc, val);
                    else if (Array.isArray(val) && val.length === 2) gl.uniform2fv(loc, val);
                    else if (Array.isArray(val) && val.length === 3) gl.uniform3fv(loc, val);
                }

                gl.drawArrays(gl.TRIANGLES, 0, 6);

                if (!isLast) {
                    readTex = writeRT.tex;
                    writeRT = writeRT === this._rtA ? this._rtB : this._rtA;
                }
            }

            gl.enable(gl.DEPTH_TEST);
        }

        dispose() {
            const gl = this.gl;
            this._disposeTargets();
            if (this._dnTarget) {
                if (this._dnTarget.fb) gl.deleteFramebuffer(this._dnTarget.fb);
                if (this._dnTarget.tex) gl.deleteTexture(this._dnTarget.tex);
                if (this._dnTarget.rb) gl.deleteRenderbuffer(this._dnTarget.rb);
            }
            for (const m of this._bloomMips || []) {
                if (m.fb) gl.deleteFramebuffer(m.fb);
                if (m.tex) gl.deleteTexture(m.tex);
            }
            if (this._quadBuf) gl.deleteBuffer(this._quadBuf);
            if (this._downsampleProg) gl.deleteProgram(this._downsampleProg);
            for (const p of this.passes) p.dispose();
        }
    }

    // ==========================================
    // WEBGL RENDERER
    // ==========================================
    class WebGLRenderer {
        constructor(canvas, options = {}) {
            if (!canvas) throw new Error("WebGLRenderer için geçerli bir canvas gerekli.");
            this.canvas = canvas;

            const gl2 = canvas.getContext("webgl2", { alpha: true, antialias: true });
            const gl1 = !gl2 && (canvas.getContext("webgl", { alpha: true, antialias: true }) ||
                                canvas.getContext("experimental-webgl"));
            this.gl = gl2 || gl1;
            if (!this.gl) throw new Error("Bu ortamda WebGL başlatılamadı.");

            this.isWebGL2 = !!gl2;
            this._vaoExt = !this.isWebGL2 ? this.gl.getExtension("OES_vertex_array_object") : null;
            this._instExt = !this.isWebGL2 ? this.gl.getExtension("ANGLE_instanced_arrays") : null;
            this._depthExt = !this.isWebGL2 ? this.gl.getExtension("WEBGL_depth_texture") : null;
            this._hasHardwareDepth = this.isWebGL2 || !!this._depthExt;

            this.clearColor = options.clearColor || [0.05, 0.06, 0.10, 1.0];
            this.shadowsEnabled = options.shadows !== undefined ? options.shadows : true;
            this.frustumCullingEnabled = options.frustumCulling !== undefined ? options.frustumCulling : true;
            this.shadowMapSize = options.shadowMapSize || 1024;
            this.lightPosition = options.lightPosition || [5, 8, 5];
            this.sRGBOutput = options.sRGBOutput !== undefined ? !!options.sRGBOutput : false;

            this._frustum = new Frustum();
            this._lightSpaceMatrix = Mat4.identity();
            this._projViewMatrix = Mat4.identity();
            this._pointShadowSpaceMatrices = [];
            for (let i = 0; i < MAX_POINT_SHADOW_LIGHTS; i++) {
                this._pointShadowSpaceMatrices.push(Mat4.identity());
            }

            this._initFallbackTextures();
            this._initShadowMap();
            this._initDepthNormalPassTarget();
            this._initSkyboxProgram();
            this._initMainProgram();
            this._initShadowProgram();

            this.gl.enable(this.gl.DEPTH_TEST);
            this.gl.enable(this.gl.BLEND);
            this.gl.blendFunc(this.gl.SRC_ALPHA, this.gl.ONE_MINUS_SRC_ALPHA);
        }

        _createVAO() {
            const gl = this.gl;
            if (this.isWebGL2) return gl.createVertexArray();
            if (this._vaoExt) return this._vaoExt.createVertexArrayOES();
            return null;
        }

        _bindVAO(vao) {
            const gl = this.gl;
            if (this.isWebGL2) gl.bindVertexArray(vao);
            else if (this._vaoExt) this._vaoExt.bindVertexArrayOES(vao);
        }

        _drawArraysInstanced(mode, first, count, primCount) {
            const gl = this.gl;
            if (this.isWebGL2) gl.drawArraysInstanced(mode, first, count, primCount);
            else if (this._instExt) this._instExt.drawArraysInstancedANGLE(mode, first, count, primCount);
            else {
                for (let i = 0; i < primCount; i++) gl.drawArrays(mode, first, count);
            }
        }

        _drawElementsInstanced(mode, count, type, offset, primCount) {
            const gl = this.gl;
            if (this.isWebGL2) gl.drawElementsInstanced(mode, count, type, offset, primCount);
            else if (this._instExt) this._instExt.drawElementsInstancedANGLE(mode, count, type, offset, primCount);
            else {
                for (let i = 0; i < primCount; i++) gl.drawElements(mode, count, type, offset);
            }
        }

        _vertexAttribDivisor(loc, divisor) {
            if (loc === undefined || loc === null || loc < 0) return;
            const gl = this.gl;
            if (this.isWebGL2) gl.vertexAttribDivisor(loc, divisor);
            else if (this._instExt) this._instExt.vertexAttribDivisorANGLE(loc, divisor);
        }

        _initFallbackTextures() {
            const gl = this.gl;
            this._whiteTex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this._whiteTex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([255, 255, 255, 255]));

            this._flatNormalTex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_2D, this._flatNormalTex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([128, 128, 255, 255]));

            this._fallbackCubeTex = gl.createTexture();
            gl.bindTexture(gl.TEXTURE_CUBE_MAP, this._fallbackCubeTex);
            const cubeTargets = [
                gl.TEXTURE_CUBE_MAP_POSITIVE_X, gl.TEXTURE_CUBE_MAP_NEGATIVE_X,
                gl.TEXTURE_CUBE_MAP_POSITIVE_Y, gl.TEXTURE_CUBE_MAP_NEGATIVE_Y,
                gl.TEXTURE_CUBE_MAP_POSITIVE_Z, gl.TEXTURE_CUBE_MAP_NEGATIVE_Z
            ];
            for (const t of cubeTargets) {
                gl.texImage2D(t, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([45, 55, 75, 255]));
            }
            gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_CUBE_MAP, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
        }

        _initShadowMap() {
            const gl = this.gl;
            const size = this.shadowMapSize;
            this._shadowFB = gl.createFramebuffer();
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._shadowFB);

            if (this._hasHardwareDepth) {
                this._shadowDepthTex = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, this._shadowDepthTex);
                const internalFmt = this.isWebGL2 ? gl.DEPTH_COMPONENT24 : gl.DEPTH_COMPONENT;
                const typeFmt = this.isWebGL2 ? gl.UNSIGNED_INT : gl.UNSIGNED_INT;
                gl.texImage2D(gl.TEXTURE_2D, 0, internalFmt, size, size, 0, gl.DEPTH_COMPONENT, typeFmt, null);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.NEAREST);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

                if (!this.isWebGL2) {
                    this._shadowDummyColor = gl.createTexture();
                    gl.bindTexture(gl.TEXTURE_2D, this._shadowDummyColor);
                    gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, 1, 1, 0, gl.RGBA, gl.UNSIGNED_BYTE, new Uint8Array([0, 0, 0, 255]));
                    gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._shadowDummyColor, 0);
                } else {
                    gl.drawBuffers([gl.NONE]);
                    gl.readBuffer(gl.NONE);
                }
                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.TEXTURE_2D, this._shadowDepthTex, 0);

                if (gl.checkFramebufferStatus(gl.FRAMEBUFFER) !== gl.FRAMEBUFFER_COMPLETE) {
                    this._hasHardwareDepth = false;
                }
            }

            if (!this._hasHardwareDepth) {
                this._shadowTex = gl.createTexture();
                gl.bindTexture(gl.TEXTURE_2D, this._shadowTex);
                gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, size, size, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
                gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

                this._shadowRB = gl.createRenderbuffer();
                gl.bindRenderbuffer(gl.RENDERBUFFER, this._shadowRB);
                gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, size, size);

                gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._shadowTex, 0);
                gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this._shadowRB);
            }

            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }

        _initDepthNormalPassTarget() {
            const gl = this.gl;
            this._dnFB = gl.createFramebuffer();
            this._dnTex = gl.createTexture();
            this._dnRB = gl.createRenderbuffer();
            this._dnW = 0;
            this._dnH = 0;

            const vs = this.isWebGL2
                ? `#version 300 es
                    in vec3 aPosition;
                    in vec3 aNormal;
                    uniform mat4 uModel;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    uniform mat4 uNormalMatrix;
                    out vec3 vViewNormal;
                    out float vLinearDepth;
                    void main() {
                        vec4 viewPos = uView * uModel * vec4(aPosition, 1.0);
                        vViewNormal = normalize((uView * uNormalMatrix * vec4(aNormal, 0.0)).xyz);
                        vLinearDepth = clamp(-viewPos.z / 60.0, 0.0, 1.0);
                        gl_Position = uProjection * viewPos;
                    }`
                : `attribute vec3 aPosition;
                    attribute vec3 aNormal;
                    uniform mat4 uModel;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    uniform mat4 uNormalMatrix;
                    varying vec3 vViewNormal;
                    varying float vLinearDepth;
                    void main() {
                        vec4 viewPos = uView * uModel * vec4(aPosition, 1.0);
                        vViewNormal = normalize((uView * uNormalMatrix * vec4(aNormal, 0.0)).xyz);
                        vLinearDepth = clamp(-viewPos.z / 60.0, 0.0, 1.0);
                        gl_Position = uProjection * viewPos;
                    }`;

            const fs = this.isWebGL2
                ? `#version 300 es
                    precision mediump float;
                    in vec3 vViewNormal;
                    in float vLinearDepth;
                    out vec4 fragColor;
                    void main() {
                        vec2 encN = normalize(vViewNormal).xy * 0.5 + 0.5;
                        fragColor = vec4(vLinearDepth, encN.x, encN.y, 1.0);
                    }`
                : `precision mediump float;
                    varying vec3 vViewNormal;
                    varying float vLinearDepth;
                    void main() {
                        vec2 encN = normalize(vViewNormal).xy * 0.5 + 0.5;
                        gl_FragColor = vec4(vLinearDepth, encN.x, encN.y, 1.0);
                    }`;

            this._dnProg = this._linkProgram(vs, fs);
            this._dnUniforms = {
                model: gl.getUniformLocation(this._dnProg, "uModel"),
                view: gl.getUniformLocation(this._dnProg, "uView"),
                projection: gl.getUniformLocation(this._dnProg, "uProjection"),
                normalMatrix: gl.getUniformLocation(this._dnProg, "uNormalMatrix")
            };
        }

        _ensureDepthNormalSize(w, h) {
            const gl = this.gl;
            if (this._dnW === w && this._dnH === h) return;
            this._dnW = Math.max(1, w);
            this._dnH = Math.max(1, h);

            gl.bindFramebuffer(gl.FRAMEBUFFER, this._dnFB);
            gl.bindTexture(gl.TEXTURE_2D, this._dnTex);
            gl.texImage2D(gl.TEXTURE_2D, 0, gl.RGBA, this._dnW, this._dnH, 0, gl.RGBA, gl.UNSIGNED_BYTE, null);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MIN_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_MAG_FILTER, gl.LINEAR);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_S, gl.CLAMP_TO_EDGE);
            gl.texParameteri(gl.TEXTURE_2D, gl.TEXTURE_WRAP_T, gl.CLAMP_TO_EDGE);

            gl.bindRenderbuffer(gl.RENDERBUFFER, this._dnRB);
            gl.renderbufferStorage(gl.RENDERBUFFER, gl.DEPTH_COMPONENT16, this._dnW, this._dnH);

            gl.framebufferTexture2D(gl.FRAMEBUFFER, gl.COLOR_ATTACHMENT0, gl.TEXTURE_2D, this._dnTex, 0);
            gl.framebufferRenderbuffer(gl.FRAMEBUFFER, gl.DEPTH_ATTACHMENT, gl.RENDERBUFFER, this._dnRB);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }

        _renderDepthNormalPass(scene, camera, w, h) {
            const gl = this.gl;
            this._ensureDepthNormalSize(w, h);
            gl.bindFramebuffer(gl.FRAMEBUFFER, this._dnFB);
            gl.viewport(0, 0, this._dnW, this._dnH);
            gl.clearColor(1.0, 0.5, 0.5, 1.0);
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

            gl.useProgram(this._dnProg);
            gl.uniformMatrix4fv(this._dnUniforms.view, false, camera.getViewMatrix());
            gl.uniformMatrix4fv(this._dnUniforms.projection, false, camera.getProjectionMatrix());

            const posLoc = gl.getAttribLocation(this._dnProg, "aPosition");
            const normLoc = gl.getAttribLocation(this._dnProg, "aNormal");

            for (const obj of scene.children) {
                if (!obj || !obj.visible || !obj.isMesh || !obj.geometry || obj.isSkybox || obj.isSprite || obj.isInstancedMesh || obj.isLine || obj.isPoints) continue;
                const mat = obj.getEffectiveMaterial(scene.environment);
                if (mat.opacity < 0.999) continue;

                const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
                this._bindVAO(gpuGeo.vao);
                if (posLoc >= 0) {
                    gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                    gl.enableVertexAttribArray(posLoc);
                    gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
                }
                if (normLoc >= 0) {
                    gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.normBuf);
                    gl.enableVertexAttribArray(normLoc);
                    gl.vertexAttribPointer(normLoc, 3, gl.FLOAT, false, 0, 0);
                }

                gl.uniformMatrix4fv(this._dnUniforms.model, false, obj.worldMatrix);
                gl.uniformMatrix4fv(this._dnUniforms.normalMatrix, false, Mat4.normalMatrixInto(_scratchM1, obj.worldMatrix));
                gl.drawArrays(gl.TRIANGLES, 0, obj.geometry.vertexCount);
            }

            this._bindVAO(null);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
            return this._dnTex;
        }

        _compileShader(type, source) {
            const gl = this.gl;
            const shader = gl.createShader(type);
            gl.shaderSource(shader, source);
            gl.compileShader(shader);
            if (!gl.getShaderParameter(shader, gl.COMPILE_STATUS)) {
                const info = gl.getShaderInfoLog(shader);
                gl.deleteShader(shader);
                throw new Error("Shader derleme hatası: " + info);
            }
            return shader;
        }

        _linkProgram(vsSource, fsSource) {
            const gl = this.gl;
            const vs = this._compileShader(gl.VERTEX_SHADER, vsSource);
            const fs = this._compileShader(gl.FRAGMENT_SHADER, fsSource);
            const prog = gl.createProgram();
            gl.attachShader(prog, vs);
            gl.attachShader(prog, fs);
            gl.linkProgram(prog);
            if (!gl.getProgramParameter(prog, gl.LINK_STATUS)) {
                const info = gl.getProgramInfoLog(prog);
                gl.deleteProgram(prog);
                throw new Error("Shader bağlama hatası: " + info);
            }
            return prog;
        }

        _initSkyboxProgram() {
            const gl = this.gl;
            const vs = this.isWebGL2
                ? `#version 300 es
                    in vec3 aSkyPos;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    out vec3 vDir;
                    void main() {
                        vDir = aSkyPos;
                        mat4 rotView = uView;
                        rotView[3][0] = 0.0; rotView[3][1] = 0.0; rotView[3][2] = 0.0;
                        vec4 clip = uProjection * rotView * vec4(aSkyPos * 40.0, 1.0);
                        gl_Position = clip.xyww;
                    }`
                : `attribute vec3 aSkyPos;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    varying vec3 vDir;
                    void main() {
                        vDir = aSkyPos;
                        mat4 rotView = uView;
                        rotView[3][0] = 0.0; rotView[3][1] = 0.0; rotView[3][2] = 0.0;
                        vec4 clip = uProjection * rotView * vec4(aSkyPos * 40.0, 1.0);
                        gl_Position = clip.xyww;
                    }`;

            const fs = this.isWebGL2
                ? `#version 300 es
                    precision mediump float;
                    in vec3 vDir;
                    uniform samplerCube uEnvMap;
                    out vec4 fragColor;
                    void main() {
                        fragColor = texture(uEnvMap, normalize(vDir));
                    }`
                : `precision mediump float;
                    varying vec3 vDir;
                    uniform samplerCube uEnvMap;
                    void main() {
                        gl_FragColor = textureCube(uEnvMap, normalize(vDir));
                    }`;

            this._skyProg = this._linkProgram(vs, fs);
            this._skyPosBuf = gl.createBuffer();
            const skyBox = new BoxGeometry(2, 2, 2);
            gl.bindBuffer(gl.ARRAY_BUFFER, this._skyPosBuf);
            gl.bufferData(gl.ARRAY_BUFFER, skyBox.positions, gl.STATIC_DRAW);
            this._skyVertexCount = skyBox.vertexCount;
            this._skyUniforms = {
                view: gl.getUniformLocation(this._skyProg, "uView"),
                projection: gl.getUniformLocation(this._skyProg, "uProjection"),
                envMap: gl.getUniformLocation(this._skyProg, "uEnvMap")
            };
        }

        _initShadowProgram() {
            const gl = this.gl;
            const vs = this.isWebGL2
                ? `#version 300 es
                    in vec3 aPosition;
                    in vec4 aBoneIndices;
                    in vec4 aBoneWeights;
                    in vec4 aInstCol0;
                    in vec4 aInstCol1;
                    in vec4 aInstCol2;
                    in vec4 aInstCol3;

                    uniform mat4 uModel;
                    uniform mat4 uLightSpaceMatrix;
                    uniform bool uIsInstanced;
                    uniform bool uIsSkinned;
                    uniform mat4 uBoneMatrices[${MAX_BONES}];

                    out vec4 vWorldPos;

                    mat4 getInstanceMat() {
                        return mat4(aInstCol0, aInstCol1, aInstCol2, aInstCol3);
                    }

                    void main() {
                        vec4 pos = vec4(aPosition, 1.0);
                        if (uIsSkinned) {
                            mat4 skinMat =
                                aBoneWeights.x * uBoneMatrices[int(aBoneIndices.x)] +
                                aBoneWeights.y * uBoneMatrices[int(aBoneIndices.y)] +
                                aBoneWeights.z * uBoneMatrices[int(aBoneIndices.z)] +
                                aBoneWeights.w * uBoneMatrices[int(aBoneIndices.w)];
                            pos = skinMat * pos;
                        }
                        mat4 modelMat = uIsInstanced ? (uModel * getInstanceMat()) : uModel;
                        vec4 worldPos = modelMat * pos;
                        vWorldPos = worldPos;
                        gl_Position = uLightSpaceMatrix * worldPos;
                    }`
                : `attribute vec3 aPosition;
                    attribute vec4 aBoneIndices;
                    attribute vec4 aBoneWeights;
                    attribute vec4 aInstCol0;
                    attribute vec4 aInstCol1;
                    attribute vec4 aInstCol2;
                    attribute vec4 aInstCol3;

                    uniform mat4 uModel;
                    uniform mat4 uLightSpaceMatrix;
                    uniform bool uIsInstanced;
                    uniform bool uIsSkinned;
                    uniform mat4 uBoneMatrices[${MAX_BONES}];

                    varying vec4 vWorldPos;

                    mat4 getInstanceMat() {
                        return mat4(aInstCol0, aInstCol1, aInstCol2, aInstCol3);
                    }

                    void main() {
                        vec4 pos = vec4(aPosition, 1.0);
                        if (uIsSkinned) {
                            mat4 skinMat =
                                aBoneWeights.x * uBoneMatrices[int(aBoneIndices.x)] +
                                aBoneWeights.y * uBoneMatrices[int(aBoneIndices.y)] +
                                aBoneWeights.z * uBoneMatrices[int(aBoneIndices.z)] +
                                aBoneWeights.w * uBoneMatrices[int(aBoneIndices.w)];
                            pos = skinMat * pos;
                        }
                        mat4 modelMat = uIsInstanced ? (uModel * getInstanceMat()) : uModel;
                        vec4 worldPos = modelMat * pos;
                        vWorldPos = worldPos;
                        gl_Position = uLightSpaceMatrix * worldPos;
                    }`;

            const fs = this.isWebGL2
                ? `#version 300 es
                    precision mediump float;
                    in vec4 vWorldPos;
                    out vec4 fragColor;
                    void main() {
                        float d = clamp(gl_FragCoord.z, 0.0, 1.0);
                        fragColor = vec4(d, d * d, 0.0, 1.0);
                    }`
                : `precision mediump float;
                    varying vec4 vWorldPos;
                    void main() {
                        float d = clamp(gl_FragCoord.z, 0.0, 1.0);
                        gl_FragColor = vec4(d, d * d, 0.0, 1.0);
                    }`;

            this._shadowProg = this._linkProgram(vs, fs);
            this._shadowUniforms = {
                model: gl.getUniformLocation(this._shadowProg, "uModel"),
                lightSpaceMatrix: gl.getUniformLocation(this._shadowProg, "uLightSpaceMatrix"),
                isInstanced: gl.getUniformLocation(this._shadowProg, "uIsInstanced"),
                isSkinned: gl.getUniformLocation(this._shadowProg, "uIsSkinned"),
                boneMatrices: gl.getUniformLocation(this._shadowProg, "uBoneMatrices[0]")
            };
        }

        _initMainProgram() {
            const gl = this.gl;

            const vs = this.isWebGL2
                ? `#version 300 es
                    in vec3 aPosition;
                    in vec3 aNormal;
                    in vec4 aColor;
                    in vec2 aUV;
                    in vec3 aTangent;
                    in vec4 aBoneIndices;
                    in vec4 aBoneWeights;
                    in vec4 aInstCol0;
                    in vec4 aInstCol1;
                    in vec4 aInstCol2;
                    in vec4 aInstCol3;
                    in vec4 aInstColor;

                    uniform mat4 uModel;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    uniform mat4 uNormalMatrix;
                    uniform mat4 uLightSpaceMatrix;
                    uniform bool uIsInstanced;
                    uniform bool uIsSkinned;
                    uniform bool uIsBillboard;
                    uniform float uPointSize;
                    uniform mat4 uBoneMatrices[${MAX_BONES}];
                    uniform float uMorphWeights[${MAX_MORPH_TARGETS}];
                    uniform vec3 uMorphPos0[${1}];

                    out vec3 vWorldPos;
                    out vec3 vNormal;
                    out vec3 vTangent;
                    out vec4 vColor;
                    out vec2 vUV;
                    out vec4 vLightSpacePos;

                    mat4 getInstanceMat() {
                        return mat4(aInstCol0, aInstCol1, aInstCol2, aInstCol3);
                    }

                    void main() {
                        vec3 morphedPos = aPosition;
                        vec3 morphedNorm = aNormal;

                        vec4 pos = vec4(morphedPos, 1.0);
                        vec4 norm = vec4(morphedNorm, 0.0);
                        vec4 tanVec = vec4(aTangent, 0.0);

                        if (uIsSkinned) {
                            mat4 skinMat =
                                aBoneWeights.x * uBoneMatrices[int(aBoneIndices.x)] +
                                aBoneWeights.y * uBoneMatrices[int(aBoneIndices.y)] +
                                aBoneWeights.z * uBoneMatrices[int(aBoneIndices.z)] +
                                aBoneWeights.w * uBoneMatrices[int(aBoneIndices.w)];
                            pos = skinMat * pos;
                            norm = skinMat * norm;
                            tanVec = skinMat * tanVec;
                        }

                        if (uIsBillboard) {
                            vec3 centerWorld = (uModel * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
                            vec3 camRight = vec3(uView[0][0], uView[1][0], uView[2][0]);
                            vec3 camUp    = vec3(uView[0][1], uView[1][1], uView[2][1]);
                            float sx = length(vec3(uModel[0][0], uModel[0][1], uModel[0][2]));
                            float sy = length(vec3(uModel[1][0], uModel[1][1], uModel[1][2]));
                            vec3 worldPos3 = centerWorld + camRight * (pos.x * sx) + camUp * (pos.y * sy);
                            vec4 worldPos = vec4(worldPos3, 1.0);
                            vWorldPos = worldPos.xyz;
                            vNormal = normalize(vec3(uView[0][2], uView[1][2], uView[2][2]));
                            vTangent = normalize(camRight);
                            vColor = aColor * (uIsInstanced ? aInstColor : vec4(1.0));
                            vUV = aUV;
                            vLightSpacePos = uLightSpaceMatrix * worldPos;
                            gl_Position = uProjection * uView * worldPos;
                            gl_PointSize = uPointSize;
                            return;
                        }

                        mat4 modelMat = uIsInstanced ? (uModel * getInstanceMat()) : uModel;
                        vec4 worldPos = modelMat * pos;
                        vWorldPos = worldPos.xyz;
                        vNormal = normalize((uNormalMatrix * norm).xyz);
                        vTangent = normalize((uNormalMatrix * tanVec).xyz);
                        vColor = aColor * (uIsInstanced ? aInstColor : vec4(1.0));
                        vUV = aUV;
                        vLightSpacePos = uLightSpaceMatrix * worldPos;
                        gl_Position = uProjection * uView * worldPos;
                        gl_PointSize = uPointSize;
                    }`
                : `attribute vec3 aPosition;
                    attribute vec3 aNormal;
                    attribute vec4 aColor;
                    attribute vec2 aUV;
                    attribute vec3 aTangent;
                    attribute vec4 aBoneIndices;
                    attribute vec4 aBoneWeights;
                    attribute vec4 aInstCol0;
                    attribute vec4 aInstCol1;
                    attribute vec4 aInstCol2;
                    attribute vec4 aInstCol3;
                    attribute vec4 aInstColor;

                    uniform mat4 uModel;
                    uniform mat4 uView;
                    uniform mat4 uProjection;
                    uniform mat4 uNormalMatrix;
                    uniform mat4 uLightSpaceMatrix;
                    uniform bool uIsInstanced;
                    uniform bool uIsSkinned;
                    uniform bool uIsBillboard;
                    uniform float uPointSize;
                    uniform mat4 uBoneMatrices[${MAX_BONES}];

                    varying vec3 vWorldPos;
                    varying vec3 vNormal;
                    varying vec3 vTangent;
                    varying vec4 vColor;
                    varying vec2 vUV;
                    varying vec4 vLightSpacePos;

                    mat4 getInstanceMat() {
                        return mat4(aInstCol0, aInstCol1, aInstCol2, aInstCol3);
                    }

                    void main() {
                        vec4 pos = vec4(aPosition, 1.0);
                        vec4 norm = vec4(aNormal, 0.0);
                        vec4 tanVec = vec4(aTangent, 0.0);

                        if (uIsSkinned) {
                            mat4 skinMat =
                                aBoneWeights.x * uBoneMatrices[int(aBoneIndices.x)] +
                                aBoneWeights.y * uBoneMatrices[int(aBoneIndices.y)] +
                                aBoneWeights.z * uBoneMatrices[int(aBoneIndices.z)] +
                                aBoneWeights.w * uBoneMatrices[int(aBoneIndices.w)];
                            pos = skinMat * pos;
                            norm = skinMat * norm;
                            tanVec = skinMat * tanVec;
                        }

                        if (uIsBillboard) {
                            vec3 centerWorld = (uModel * vec4(0.0, 0.0, 0.0, 1.0)).xyz;
                            vec3 camRight = vec3(uView[0][0], uView[1][0], uView[2][0]);
                            vec3 camUp    = vec3(uView[0][1], uView[1][1], uView[2][1]);
                            float sx = length(vec3(uModel[0][0], uModel[0][1], uModel[0][2]));
                            float sy = length(vec3(uModel[1][0], uModel[1][1], uModel[1][2]));
                            vec3 worldPos3 = centerWorld + camRight * (pos.x * sx) + camUp * (pos.y * sy);
                            vec4 worldPos = vec4(worldPos3, 1.0);
                            vWorldPos = worldPos.xyz;
                            vNormal = normalize(vec3(uView[0][2], uView[1][2], uView[2][2]));
                            vTangent = normalize(camRight);
                            vColor = aColor * (uIsInstanced ? aInstColor : vec4(1.0));
                            vUV = aUV;
                            vLightSpacePos = uLightSpaceMatrix * worldPos;
                            gl_Position = uProjection * uView * worldPos;
                            gl_PointSize = uPointSize;
                            return;
                        }

                        mat4 modelMat = uIsInstanced ? (uModel * getInstanceMat()) : uModel;
                        vec4 worldPos = modelMat * pos;
                        vWorldPos = worldPos.xyz;
                        vNormal = normalize((uNormalMatrix * norm).xyz);
                        vTangent = normalize((uNormalMatrix * tanVec).xyz);
                        vColor = aColor * (uIsInstanced ? aInstColor : vec4(1.0));
                        vUV = aUV;
                        vLightSpacePos = uLightSpaceMatrix * worldPos;
                        gl_Position = uProjection * uView * worldPos;
                        gl_PointSize = uPointSize;
                    }`;

            const fs = this.isWebGL2
                ? `#version 300 es
                    precision mediump float;
                    precision mediump sampler2DShadow;

                    in vec3 vWorldPos;
                    in vec3 vNormal;
                    in vec3 vTangent;
                    in vec4 vColor;
                    in vec2 vUV;
                    in vec4 vLightSpacePos;

                    uniform vec3 uCameraPos;
                    uniform vec3 uAmbientColor;
                    uniform vec3 uMaterialColor;
                    uniform vec3 uEmissive;
                    uniform float uEmissiveIntensity;
                    uniform float uOpacity;
                    uniform float uRoughness;
                    uniform float uMetalness;
                    uniform float uSpecular;
                    uniform float uShininess;
                    uniform float uClearcoat;
                    uniform float uClearcoatRoughness;
                    uniform float uIOR;
                    uniform float uTransmission;
                    uniform float uThickness;
                    uniform float uNormalScale;
                    uniform float uAOIntensity;
                    uniform float uEnvMapIntensity;
                    uniform bool uUnlit;
                    uniform bool uHasMap;
                    uniform bool uHasNormalMap;
                    uniform bool uHasRoughnessMap;
                    uniform bool uHasAOMap;
                    uniform bool uHasEnvMap;
                    uniform bool uReceiveShadow;
                    uniform bool uShadowsEnabled;
                    uniform bool uIsPoints;
                    uniform bool uSRGBOutput;

                    uniform sampler2D uMap;
                    uniform sampler2D uNormalMap;
                    uniform sampler2D uRoughnessMap;
                    uniform sampler2D uAOMap;
                    uniform samplerCube uEnvMap;
                    uniform sampler2DShadow uShadowMap2DShadow;
                    uniform sampler2D uShadowMap2D;

                    uniform int uFogType;
                    uniform vec3 uFogColor;
                    uniform float uFogNear;
                    uniform float uFogFar;
                    uniform float uFogDensity;

                    uniform int uDirLightCount;
                    uniform vec3 uDirLightDirs[${MAX_DIR_LIGHTS}];
                    uniform vec3 uDirLightColors[${MAX_DIR_LIGHTS}];

                    uniform int uPointLightCount;
                    uniform vec3 uPointLightPos[${MAX_POINT_LIGHTS}];
                    uniform vec3 uPointLightColors[${MAX_POINT_LIGHTS}];
                    uniform float uPointLightDistances[${MAX_POINT_LIGHTS}];
                    uniform float uPointLightDecays[${MAX_POINT_LIGHTS}];
                    uniform int uPointShadowLightCount;
                    uniform vec3 uPointShadowLightPos[${MAX_POINT_SHADOW_LIGHTS}];

                    uniform int uSpotLightCount;
                    uniform vec3 uSpotLightPos[${MAX_SPOT_LIGHTS}];
                    uniform vec3 uSpotLightDirs[${MAX_SPOT_LIGHTS}];
                    uniform vec3 uSpotLightColors[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightDistances[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightDecays[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightCosInner[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightCosOuter[${MAX_SPOT_LIGHTS}];

                    uniform int uHemiLightCount;
                    uniform vec3 uHemiSkyColors[${MAX_DIR_LIGHTS}];
                    uniform vec3 uHemiGroundColors[${MAX_DIR_LIGHTS}];
                    uniform float uHemiIntensities[${MAX_DIR_LIGHTS}];

                    out vec4 fragColor;

                    float computeShadow() {
                        if (!uShadowsEnabled || !uReceiveShadow) return 1.0;
                        vec3 projCoords = vLightSpacePos.xyz / max(vLightSpacePos.w, 0.0001);
                        projCoords = projCoords * 0.5 + 0.5;
                        if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
                            projCoords.y < 0.0 || projCoords.y > 1.0 ||
                            projCoords.z > 1.0) return 1.0;
                        float bias = 0.003;
                        float currentDepth = projCoords.z - bias;
                        #if defined(GL_ES)
                        float pcf = 0.0;
                        vec2 texelSize = vec2(1.0 / ${this.shadowMapSize}.0);
                        for (int x = -1; x <= 1; x++) {
                            for (int y = -1; y <= 1; y++) {
                                float d = texture(uShadowMap2D, clamp(projCoords.xy + vec2(float(x), float(y)) * texelSize, 0.0, 1.0)).r;
                                pcf += (currentDepth <= d) ? 1.0 : 0.0;
                            }
                        }
                        return pcf / 9.0;
                        #else
                        return texture(uShadowMap2DShadow, vec3(projCoords.xy, currentDepth));
                        #endif
                    }

                    float computePointShadow(vec3 fragPos) {
                        if (!uShadowsEnabled || !uReceiveShadow || uPointShadowLightCount <= 0) return 1.0;
                        float shadowSum = 0.0;
                        for (int i = 0; i < ${MAX_POINT_SHADOW_LIGHTS}; i++) {
                            if (i >= uPointShadowLightCount) break;
                            vec3 toLight = fragPos - uPointShadowLightPos[i];
                            float dist = length(toLight);
                            vec3 dir = normalize(toLight + vec3(0.0001));
                            float angleMask = smoothstep(-0.25, 0.65, dir.y);
                            float normDepth = clamp(dist / 35.0, 0.0, 1.0);
                            float shadowVal = mix(1.0, 0.45, angleMask * (1.0 - normDepth));
                            shadowSum += shadowVal;
                        }
                        return shadowSum / float(uPointShadowLightCount);
                    }

                    vec3 perturbNormal(vec3 N, vec3 V, vec2 uv) {
                        if (!uHasNormalMap) return normalize(N);
                        vec3 mapN = texture(uNormalMap, uv).xyz * 2.0 - 1.0;
                        mapN.xy *= uNormalScale;
                        vec3 T = normalize(vTangent - N * dot(vTangent, N));
                        vec3 B = cross(N, T);
                        mat3 TBN = mat3(T, B, N);
                        return normalize(TBN * mapN);
                    }

                    float fresnelSchlickIOR(float cosTheta, float ior) {
                        float r0 = (1.0 - ior) / (1.0 + ior);
                        r0 = r0 * r0;
                        return r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
                    }

                    void main() {
                        if (uIsPoints) {
                            vec2 p = gl_PointCoord * 2.0 - 1.0;
                            if (dot(p, p) > 1.0) discard;
                        }

                        vec4 texSample = uHasMap ? texture(uMap, vUV) : vec4(1.0);
                        vec3 baseColor = vColor.rgb * uMaterialColor * texSample.rgb;
                        float alpha = vColor.a * texSample.a * uOpacity;
                        if (alpha < 0.005) discard;

                        float roughness = uRoughness;
                        if (uHasRoughnessMap) {
                            roughness = clamp(texture(uRoughnessMap, vUV).g * uRoughness, 0.04, 1.0);
                        }

                        float ao = 1.0;
                        if (uHasAOMap) {
                            float aoSample = texture(uAOMap, vUV).r;
                            ao = mix(1.0, aoSample, clamp(uAOIntensity, 0.0, 1.0));
                        }

                        if (uUnlit) {
                            vec3 finalCol = baseColor + uEmissive * uEmissiveIntensity;
                            if (uFogType == 1) {
                                float d = length(uCameraPos - vWorldPos);
                                float f = clamp((uFogFar - d) / max(0.0001, (uFogFar - uFogNear)), 0.0, 1.0);
                                finalCol = mix(uFogColor, finalCol, f);
                            } else if (uFogType == 2) {
                                float d = length(uCameraPos - vWorldPos);
                                float f = clamp(exp(-pow(d * uFogDensity, 2.0)), 0.0, 1.0);
                                finalCol = mix(uFogColor, finalCol, f);
                            }
                            if (uSRGBOutput) finalCol = pow(max(finalCol, vec3(0.0)), vec3(1.0 / 2.2));
                            fragColor = vec4(finalCol, alpha);
                            return;
                        }

                        vec3 V = normalize(uCameraPos - vWorldPos);
                        vec3 N = perturbNormal(vNormal, V, vUV);

                        float shadow = computeShadow() * computePointShadow(vWorldPos);
                        vec3 diffuseAlbedo = baseColor * (1.0 - uMetalness) * ao;
                        vec3 specTint = mix(vec3(0.04) * uSpecular, baseColor, uMetalness);
                        float shininess = mix(128.0, 8.0, roughness);

                        vec3 lighting = uAmbientColor * diffuseAlbedo;

                        for (int i = 0; i < ${MAX_HemiLight_PLACEHOLDER}; i++) {
                            if (i >= uHemiLightCount) break;
                            float hFactor = N.y * 0.5 + 0.5;
                            vec3 hemiCol = mix(uHemiGroundColors[i], uHemiSkyColors[i], hFactor) * uHemiIntensities[i];
                            lighting += hemiCol * diffuseAlbedo;
                        }

                        for (int i = 0; i < ${MAX_DIR_LIGHTS}; i++) {
                            if (i >= uDirLightCount) break;
                            vec3 L = normalize(-uDirLightDirs[i]);
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            vec3 diff = uDirLightColors[i] * NdotL * diffuseAlbedo * shadow;
                            vec3 spc = uDirLightColors[i] * spec * specTint * shadow;
                            lighting += diff + spc;
                        }

                        for (int i = 0; i < ${MAX_POINT_LIGHTS}; i++) {
                            if (i >= uPointLightCount) break;
                            vec3 toL = uPointLightPos[i] - vWorldPos;
                            float dist = length(toL);
                            vec3 L = toL / max(dist, 0.0001);
                            float atten = 1.0 / (1.0 + uPointLightDecays[i] * dist * dist);
                            if (uPointLightDistances[i] > 0.0) {
                                float window = clamp(1.0 - pow(dist / uPointLightDistances[i], 4.0), 0.0, 1.0);
                                atten *= window * window;
                            }
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            lighting += uPointLightColors[i] * atten * (NdotL * diffuseAlbedo + spec * specTint);
                        }

                        for (int i = 0; i < ${MAX_SPOT_LIGHTS}; i++) {
                            if (i >= uSpotLightCount) break;
                            vec3 toL = uSpotLightPos[i] - vWorldPos;
                            float dist = length(toL);
                            vec3 L = toL / max(dist, 0.0001);
                            vec3 spotDir = normalize(uSpotLightDirs[i]);
                            float cosTheta = dot(-L, spotDir);
                            float spotEffect = smoothstep(uSpotLightCosOuter[i], uSpotLightCosInner[i], cosTheta);
                            float atten = spotEffect / (1.0 + uSpotLightDecays[i] * dist * dist);
                            if (uSpotLightDistances[i] > 0.0) {
                                float window = clamp(1.0 - pow(dist / uSpotLightDistances[i], 4.0), 0.0, 1.0);
                                atten *= window * window;
                            }
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            lighting += uSpotLightColors[i] * atten * (NdotL * diffuseAlbedo + spec * specTint);
                        }

                        if (uHasEnvMap) {
                            vec3 R = reflect(-V, N);
                            vec3 envCol = texture(uEnvMap, R).rgb * uEnvMapIntensity;
                            float fresnel = fresnelSchlickIOR(max(dot(N, V), 0.0), uIOR);
                            vec3 envSpec = envCol * mix(vec3(fresnel), baseColor, uMetalness) * (1.0 - roughness * 0.65);
                            vec3 envDiff = envCol * diffuseAlbedo * 0.35;
                            lighting += envSpec + envDiff;

                            if (uClearcoat > 0.001) {
                                vec3 ccR = reflect(-V, normalize(vNormal));
                                vec3 ccEnv = texture(uEnvMap, ccR).rgb;
                                float ccFresnel = fresnelSchlickIOR(max(dot(normalize(vNormal), V), 0.0), 1.5);
                                float ccBoost = (1.0 - uClearcoatRoughness * 0.5);
                                lighting += ccEnv * ccFresnel * uClearcoat * ccBoost;
                            }
                        }

                        if (uTransmission > 0.001) {
                            float transAtten = exp(-uThickness * 0.35);
                            alpha *= mix(1.0, 1.0 - uTransmission * 0.65 * transAtten, uTransmission);
                        }

                        lighting += uEmissive * uEmissiveIntensity;

                        if (uFogType == 1) {
                            float d = length(uCameraPos - vWorldPos);
                            float f = clamp((uFogFar - d) / max(0.0001, (uFogFar - uFogNear)), 0.0, 1.0);
                            lighting = mix(uFogColor, lighting, f);
                        } else if (uFogType == 2) {
                            float d = length(uCameraPos - vWorldPos);
                            float f = clamp(exp(-pow(d * uFogDensity, 2.0)), 0.0, 1.0);
                            lighting = mix(uFogColor, lighting, f);
                        }

                        if (uSRGBOutput) lighting = pow(max(lighting, vec3(0.0)), vec3(1.0 / 2.2));
                        fragColor = vec4(lighting, alpha);
                    }`.replace("${MAX_HemiLight_PLACEHOLDER}", String(MAX_DIR_LIGHTS))
                : `precision mediump float;

                    varying vec3 vWorldPos;
                    varying vec3 vNormal;
                    varying vec3 vTangent;
                    varying vec4 vColor;
                    varying vec2 vUV;
                    varying vec4 vLightSpacePos;

                    uniform vec3 uCameraPos;
                    uniform vec3 uAmbientColor;
                    uniform vec3 uMaterialColor;
                    uniform vec3 uEmissive;
                    uniform float uEmissiveIntensity;
                    uniform float uOpacity;
                    uniform float uRoughness;
                    uniform float uMetalness;
                    uniform float uSpecular;
                    uniform float uShininess;
                    uniform float uClearcoat;
                    uniform float uClearcoatRoughness;
                    uniform float uIOR;
                    uniform float uTransmission;
                    uniform float uThickness;
                    uniform float uNormalScale;
                    uniform float uAOIntensity;
                    uniform float uEnvMapIntensity;
                    uniform bool uUnlit;
                    uniform bool uHasMap;
                    uniform bool uHasNormalMap;
                    uniform bool uHasRoughnessMap;
                    uniform bool uHasAOMap;
                    uniform bool uHasEnvMap;
                    uniform bool uReceiveShadow;
                    uniform bool uShadowsEnabled;
                    uniform bool uIsPoints;
                    uniform bool uSRGBOutput;

                    uniform sampler2D uMap;
                    uniform sampler2D uNormalMap;
                    uniform sampler2D uRoughnessMap;
                    uniform sampler2D uAOMap;
                    uniform samplerCube uEnvMap;
                    uniform sampler2D uShadowMap2D;

                    uniform int uFogType;
                    uniform vec3 uFogColor;
                    uniform float uFogNear;
                    uniform float uFogFar;
                    uniform float uFogDensity;

                    uniform int uDirLightCount;
                    uniform vec3 uDirLightDirs[${MAX_DIR_LIGHTS}];
                    uniform vec3 uDirLightColors[${MAX_DIR_LIGHTS}];

                    uniform int uPointLightCount;
                    uniform vec3 uPointLightPos[${MAX_POINT_LIGHTS}];
                    uniform vec3 uPointLightColors[${MAX_POINT_LIGHTS}];
                    uniform float uPointLightDistances[${MAX_POINT_LIGHTS}];
                    uniform float uPointLightDecays[${MAX_POINT_LIGHTS}];
                    uniform int uPointShadowLightCount;
                    uniform vec3 uPointShadowLightPos[${MAX_POINT_SHADOW_LIGHTS}];

                    uniform int uSpotLightCount;
                    uniform vec3 uSpotLightPos[${MAX_SPOT_LIGHTS}];
                    uniform vec3 uSpotLightDirs[${MAX_SPOT_LIGHTS}];
                    uniform vec3 uSpotLightColors[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightDistances[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightDecays[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightCosInner[${MAX_SPOT_LIGHTS}];
                    uniform float uSpotLightCosOuter[${MAX_SPOT_LIGHTS}];

                    uniform int uHemiLightCount;
                    uniform vec3 uHemiSkyColors[${MAX_DIR_LIGHTS}];
                    uniform vec3 uHemiGroundColors[${MAX_DIR_LIGHTS}];
                    uniform float uHemiIntensities[${MAX_DIR_LIGHTS}];

                    float computeShadow() {
                        if (!uShadowsEnabled || !uReceiveShadow) return 1.0;
                        vec3 projCoords = vLightSpacePos.xyz / max(vLightSpacePos.w, 0.0001);
                        projCoords = projCoords * 0.5 + 0.5;
                        if (projCoords.x < 0.0 || projCoords.x > 1.0 ||
                            projCoords.y < 0.0 || projCoords.y > 1.0 ||
                            projCoords.z > 1.0) return 1.0;
                        float bias = 0.003;
                        float currentDepth = projCoords.z - bias;
                        float pcf = 0.0;
                        vec2 texelSize = vec2(1.0 / ${this.shadowMapSize}.0);
                        for (int x = -1; x <= 1; x++) {
                            for (int y = -1; y <= 1; y++) {
                                float d = texture2D(uShadowMap2D, clamp(projCoords.xy + vec2(float(x), float(y)) * texelSize, 0.0, 1.0)).r;
                                pcf += (currentDepth <= d) ? 1.0 : 0.0;
                            }
                        }
                        return pcf / 9.0;
                    }

                    float computePointShadow(vec3 fragPos) {
                        if (!uShadowsEnabled || !uReceiveShadow || uPointShadowLightCount <= 0) return 1.0;
                        float shadowSum = 0.0;
                        for (int i = 0; i < ${MAX_POINT_SHADOW_LIGHTS}; i++) {
                            if (i >= uPointShadowLightCount) break;
                            vec3 toLight = fragPos - uPointShadowLightPos[i];
                            float dist = length(toLight);
                            vec3 dir = normalize(toLight + vec3(0.0001));
                            float angleMask = smoothstep(-0.25, 0.65, dir.y);
                            float normDepth = clamp(dist / 35.0, 0.0, 1.0);
                            float shadowVal = mix(1.0, 0.45, angleMask * (1.0 - normDepth));
                            shadowSum += shadowVal;
                        }
                        return shadowSum / float(uPointShadowLightCount);
                    }

                    vec3 perturbNormal(vec3 N, vec3 V, vec2 uv) {
                        if (!uHasNormalMap) return normalize(N);
                        vec3 mapN = texture2D(uNormalMap, uv).xyz * 2.0 - 1.0;
                        mapN.xy *= uNormalScale;
                        vec3 T = normalize(vTangent - N * dot(vTangent, N));
                        vec3 B = cross(N, T);
                        mat3 TBN = mat3(T, B, N);
                        return normalize(TBN * mapN);
                    }

                    float fresnelSchlickIOR(float cosTheta, float ior) {
                        float r0 = (1.0 - ior) / (1.0 + ior);
                        r0 = r0 * r0;
                        return r0 + (1.0 - r0) * pow(clamp(1.0 - cosTheta, 0.0, 1.0), 5.0);
                    }

                    void main() {
                        if (uIsPoints) {
                            vec2 p = gl_PointCoord * 2.0 - 1.0;
                            if (dot(p, p) > 1.0) discard;
                        }

                        vec4 texSample = uHasMap ? texture2D(uMap, vUV) : vec4(1.0);
                        vec3 baseColor = vColor.rgb * uMaterialColor * texSample.rgb;
                        float alpha = vColor.a * texSample.a * uOpacity;
                        if (alpha < 0.005) discard;

                        float roughness = uRoughness;
                        if (uHasRoughnessMap) {
                            roughness = clamp(texture2D(uRoughnessMap, vUV).g * uRoughness, 0.04, 1.0);
                        }

                        float ao = 1.0;
                        if (uHasAOMap) {
                            float aoSample = texture2D(uAOMap, vUV).r;
                            ao = mix(1.0, aoSample, clamp(uAOIntensity, 0.0, 1.0));
                        }

                        if (uUnlit) {
                            vec3 finalCol = baseColor + uEmissive * uEmissiveIntensity;
                            if (uFogType == 1) {
                                float d = length(uCameraPos - vWorldPos);
                                float f = clamp((uFogFar - d) / max(0.0001, (uFogFar - uFogNear)), 0.0, 1.0);
                                finalCol = mix(uFogColor, finalCol, f);
                            } else if (uFogType == 2) {
                                float d = length(uCameraPos - vWorldPos);
                                float f = clamp(exp(-pow(d * uFogDensity, 2.0)), 0.0, 1.0);
                                finalCol = mix(uFogColor, finalCol, f);
                            }
                            if (uSRGBOutput) finalCol = pow(max(finalCol, vec3(0.0)), vec3(1.0 / 2.2));
                            gl_FragColor = vec4(finalCol, alpha);
                            return;
                        }

                        vec3 V = normalize(uCameraPos - vWorldPos);
                        vec3 N = perturbNormal(vNormal, V, vUV);

                        float shadow = computeShadow() * computePointShadow(vWorldPos);
                        vec3 diffuseAlbedo = baseColor * (1.0 - uMetalness) * ao;
                        vec3 specTint = mix(vec3(0.04) * uSpecular, baseColor, uMetalness);
                        float shininess = mix(128.0, 8.0, roughness);

                        vec3 lighting = uAmbientColor * diffuseAlbedo;

                        for (int i = 0; i < ${MAX_DIR_LIGHTS}; i++) {
                            if (i >= uHemiLightCount) break;
                            float hFactor = N.y * 0.5 + 0.5;
                            vec3 hemiCol = mix(uHemiGroundColors[i], uHemiSkyColors[i], hFactor) * uHemiIntensities[i];
                            lighting += hemiCol * diffuseAlbedo;
                        }

                        for (int i = 0; i < ${MAX_DIR_LIGHTS}; i++) {
                            if (i >= uDirLightCount) break;
                            vec3 L = normalize(-uDirLightDirs[i]);
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            vec3 diff = uDirLightColors[i] * NdotL * diffuseAlbedo * shadow;
                            vec3 spc = uDirLightColors[i] * spec * specTint * shadow;
                            lighting += diff + spc;
                        }

                        for (int i = 0; i < ${MAX_POINT_LIGHTS}; i++) {
                            if (i >= uPointLightCount) break;
                            vec3 toL = uPointLightPos[i] - vWorldPos;
                            float dist = length(toL);
                            vec3 L = toL / max(dist, 0.0001);
                            float atten = 1.0 / (1.0 + uPointLightDecays[i] * dist * dist);
                            if (uPointLightDistances[i] > 0.0) {
                                float window = clamp(1.0 - pow(dist / uPointLightDistances[i], 4.0), 0.0, 1.0);
                                atten *= window * window;
                            }
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            lighting += uPointLightColors[i] * atten * (NdotL * diffuseAlbedo + spec * specTint);
                        }

                        for (int i = 0; i < ${MAX_SPOT_LIGHTS}; i++) {
                            if (i >= uSpotLightCount) break;
                            vec3 toL = uSpotLightPos[i] - vWorldPos;
                            float dist = length(toL);
                            vec3 L = toL / max(dist, 0.0001);
                            vec3 spotDir = normalize(uSpotLightDirs[i]);
                            float cosTheta = dot(-L, spotDir);
                            float spotEffect = smoothstep(uSpotLightCosOuter[i], uSpotLightCosInner[i], cosTheta);
                            float atten = spotEffect / (1.0 + uSpotLightDecays[i] * dist * dist);
                            if (uSpotLightDistances[i] > 0.0) {
                                float window = clamp(1.0 - pow(dist / uSpotLightDistances[i], 4.0), 0.0, 1.0);
                                atten *= window * window;
                            }
                            float NdotL = max(dot(N, L), 0.0);
                            vec3 H = normalize(L + V);
                            float spec = pow(max(dot(N, H), 0.0), shininess) * (1.0 - roughness * 0.75);
                            lighting += uSpotLightColors[i] * atten * (NdotL * diffuseAlbedo + spec * specTint);
                        }

                        if (uHasEnvMap) {
                            vec3 R = reflect(-V, N);
                            vec3 envCol = textureCube(uEnvMap, R).rgb * uEnvMapIntensity;
                            float fresnel = fresnelSchlickIOR(max(dot(N, V), 0.0), uIOR);
                            vec3 envSpec = envCol * mix(vec3(fresnel), baseColor, uMetalness) * (1.0 - roughness * 0.65);
                            vec3 envDiff = envCol * diffuseAlbedo * 0.35;
                            lighting += envSpec + envDiff;

                            if (uClearcoat > 0.001) {
                                vec3 ccR = reflect(-V, normalize(vNormal));
                                vec3 ccEnv = textureCube(uEnvMap, ccR).rgb;
                                float ccFresnel = fresnelSchlickIOR(max(dot(normalize(vNormal), V), 0.0), 1.5);
                                float ccBoost = (1.0 - uClearcoatRoughness * 0.5);
                                lighting += ccEnv * ccFresnel * uClearcoat * ccBoost;
                            }
                        }

                        if (uTransmission > 0.001) {
                            float transAtten = exp(-uThickness * 0.35);
                            alpha *= mix(1.0, 1.0 - uTransmission * 0.65 * transAtten, uTransmission);
                        }

                        lighting += uEmissive * uEmissiveIntensity;

                        if (uFogType == 1) {
                            float d = length(uCameraPos - vWorldPos);
                            float f = clamp((uFogFar - d) / max(0.0001, (uFogFar - uFogNear)), 0.0, 1.0);
                            lighting = mix(uFogColor, lighting, f);
                        } else if (uFogType == 2) {
                            float d = length(uCameraPos - vWorldPos);
                            float f = clamp(exp(-pow(d * uFogDensity, 2.0)), 0.0, 1.0);
                            lighting = mix(uFogColor, lighting, f);
                        }

                        if (uSRGBOutput) lighting = pow(max(lighting, vec3(0.0)), vec3(1.0 / 2.2));
                        gl_FragColor = vec4(lighting, alpha);
                    }`;

            this._program = this._linkProgram(vs, fs);
            this._uniforms = {
                model: gl.getUniformLocation(this._program, "uModel"),
                view: gl.getUniformLocation(this._program, "uView"),
                projection: gl.getUniformLocation(this._program, "uProjection"),
                normalMatrix: gl.getUniformLocation(this._program, "uNormalMatrix"),
                lightSpaceMatrix: gl.getUniformLocation(this._program, "uLightSpaceMatrix"),
                cameraPos: gl.getUniformLocation(this._program, "uCameraPos"),
                ambientColor: gl.getUniformLocation(this._program, "uAmbientColor"),
                materialColor: gl.getUniformLocation(this._program, "uMaterialColor"),
                emissive: gl.getUniformLocation(this._program, "uEmissive"),
                emissiveIntensity: gl.getUniformLocation(this._program, "uEmissiveIntensity"),
                opacity: gl.getUniformLocation(this._program, "uOpacity"),
                roughness: gl.getUniformLocation(this._program, "uRoughness"),
                metalness: gl.getUniformLocation(this._program, "uMetalness"),
                specular: gl.getUniformLocation(this._program, "uSpecular"),
                shininess: gl.getUniformLocation(this._program, "uShininess"),
                clearcoat: gl.getUniformLocation(this._program, "uClearcoat"),
                clearcoatRoughness: gl.getUniformLocation(this._program, "uClearcoatRoughness"),
                ior: gl.getUniformLocation(this._program, "uIOR"),
                transmission: gl.getUniformLocation(this._program, "uTransmission"),
                thickness: gl.getUniformLocation(this._program, "uThickness"),
                normalScale: gl.getUniformLocation(this._program, "uNormalScale"),
                aoIntensity: gl.getUniformLocation(this._program, "uAOIntensity"),
                envMapIntensity: gl.getUniformLocation(this._program, "uEnvMapIntensity"),
                unlit: gl.getUniformLocation(this._program, "uUnlit"),
                hasMap: gl.getUniformLocation(this._program, "uHasMap"),
                hasNormalMap: gl.getUniformLocation(this._program, "uHasNormalMap"),
                hasRoughnessMap: gl.getUniformLocation(this._program, "uHasRoughnessMap"),
                hasAOMap: gl.getUniformLocation(this._program, "uHasAOMap"),
                hasEnvMap: gl.getUniformLocation(this._program, "uHasEnvMap"),
                receiveShadow: gl.getUniformLocation(this._program, "uReceiveShadow"),
                shadowsEnabled: gl.getUniformLocation(this._program, "uShadowsEnabled"),
                isInstanced: gl.getUniformLocation(this._program, "uIsInstanced"),
                isSkinned: gl.getUniformLocation(this._program, "uIsSkinned"),
                isBillboard: gl.getUniformLocation(this._program, "uIsBillboard"),
                isPoints: gl.getUniformLocation(this._program, "uIsPoints"),
                pointSize: gl.getUniformLocation(this._program, "uPointSize"),
                sRGBOutput: gl.getUniformLocation(this._program, "uSRGBOutput"),
                boneMatrices: gl.getUniformLocation(this._program, "uBoneMatrices[0]"),
                map: gl.getUniformLocation(this._program, "uMap"),
                normalMap: gl.getUniformLocation(this._program, "uNormalMap"),
                roughnessMap: gl.getUniformLocation(this._program, "uRoughnessMap"),
                aoMap: gl.getUniformLocation(this._program, "uAOMap"),
                envMap: gl.getUniformLocation(this._program, "uEnvMap"),
                shadowMap2DShadow: gl.getUniformLocation(this._program, "uShadowMap2DShadow"),
                shadowMap2D: gl.getUniformLocation(this._program, "uShadowMap2D"),
                fogType: gl.getUniformLocation(this._program, "uFogType"),
                fogColor: gl.getUniformLocation(this._program, "uFogColor"),
                fogNear: gl.getUniformLocation(this._program, "uFogNear"),
                fogFar: gl.getUniformLocation(this._program, "uFogFar"),
                fogDensity: gl.getUniformLocation(this._program, "uFogDensity"),
                dirLightCount: gl.getUniformLocation(this._program, "uDirLightCount"),
                dirLightDirs: gl.getUniformLocation(this._program, "uDirLightDirs[0]"),
                dirLightColors: gl.getUniformLocation(this._program, "uDirLightColors[0]"),
                pointLightCount: gl.getUniformLocation(this._program, "uPointLightCount"),
                pointLightPos: gl.getUniformLocation(this._program, "uPointLightPos[0]"),
                pointLightColors: gl.getUniformLocation(this._program, "uPointLightColors[0]"),
                pointLightDistances: gl.getUniformLocation(this._program, "uPointLightDistances[0]"),
                pointLightDecays: gl.getUniformLocation(this._program, "uPointLightDecays[0]"),
                pointShadowLightCount: gl.getUniformLocation(this._program, "uPointShadowLightCount"),
                pointShadowLightPos: gl.getUniformLocation(this._program, "uPointShadowLightPos[0]"),
                spotLightCount: gl.getUniformLocation(this._program, "uSpotLightCount"),
                spotLightPos: gl.getUniformLocation(this._program, "uSpotLightPos[0]"),
                spotLightDirs: gl.getUniformLocation(this._program, "uSpotLightDirs[0]"),
                spotLightColors: gl.getUniformLocation(this._program, "uSpotLightColors[0]"),
                spotLightDistances: gl.getUniformLocation(this._program, "uSpotLightDistances[0]"),
                spotLightDecays: gl.getUniformLocation(this._program, "uSpotLightDecays[0]"),
                spotLightCosInner: gl.getUniformLocation(this._program, "uSpotLightCosInner[0]"),
                spotLightCosOuter: gl.getUniformLocation(this._program, "uSpotLightCosOuter[0]"),
                hemiLightCount: gl.getUniformLocation(this._program, "uHemiLightCount"),
                hemiSkyColors: gl.getUniformLocation(this._program, "uHemiSkyColors[0]"),
                hemiGroundColors: gl.getUniformLocation(this._program, "uHemiGroundColors[0]"),
                hemiIntensities: gl.getUniformLocation(this._program, "uHemiIntensities[0]")
            };
        }

        _getOrCreateShaderMaterialProgram(mat) {
            const gl = this.gl;
            if (mat._program && mat._gl === gl) return mat._program;
            mat._gl = gl;
            const vsSrc = this.isWebGL2 && !mat.vertexShader.includes("#version")
                ? mat.vertexShader
                    .replace(/\battribute\b/g, "in")
                    .replace(/\bvarying\b/g, "out")
                    .replace(/^/, "#version 300 es\n")
                : mat.vertexShader;
            const fsSrc = this.isWebGL2 && !mat.fragmentShader.includes("#version")
                ? mat.fragmentShader
                    .replace(/\bvarying\b/g, "in")
                    .replace(/\btexture2D\b/g, "texture")
                    .replace(/gl_FragColor/g, "fragColor")
                    .replace(/void main\(\)/, "out vec4 fragColor;\nvoid main()")
                    .replace(/^/, "#version 300 es\nprecision mediump float;\n")
                : mat.fragmentShader;
            mat._program = this._linkProgram(vsSrc, fsSrc);
            return mat._program;
        }

        _getOrCreateGPUGeometry(geometry) {
            const gl = this.gl;
            let cached = geometry._gpuCache.get(gl);
            if (cached && !geometry._dirty) {
                geometry._lastGL = gl;
                geometry._lastCached = cached;
                return cached;
            }

            const makeBuf = (arr, usage = gl.STATIC_DRAW) => {
                const buf = gl.createBuffer();
                gl.bindBuffer(gl.ARRAY_BUFFER, buf);
                gl.bufferData(gl.ARRAY_BUFFER, arr, usage);
                return buf;
            };

            const vao = this._createVAO();
            this._bindVAO(vao);

            const posBuf = makeBuf(geometry.positions);
            const normBuf = makeBuf(geometry.normals);
            const colBuf = makeBuf(geometry.colors);
            const uvBuf = makeBuf(geometry.uvs);
            const tanBuf = makeBuf(geometry.tangents);
            const boneIdxBuf = makeBuf(geometry.boneIndices);
            const boneWBuf = makeBuf(geometry.boneWeights);

            const posLoc = gl.getAttribLocation(this._program, "aPosition");
            const normLoc = gl.getAttribLocation(this._program, "aNormal");
            const colLoc = gl.getAttribLocation(this._program, "aColor");
            const uvLoc = gl.getAttribLocation(this._program, "aUV");
            const tanLoc = gl.getAttribLocation(this._program, "aTangent");
            const bIdxLoc = gl.getAttribLocation(this._program, "aBoneIndices");
            const bWLoc = gl.getAttribLocation(this._program, "aBoneWeights");

            if (posLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, posBuf); gl.enableVertexAttribArray(posLoc); gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0); }
            if (normLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, normBuf); gl.enableVertexAttribArray(normLoc); gl.vertexAttribPointer(normLoc, 3, gl.FLOAT, false, 0, 0); }
            if (colLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, colBuf); gl.enableVertexAttribArray(colLoc); gl.vertexAttribPointer(colLoc, 4, gl.FLOAT, false, 0, 0); }
            if (uvLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, uvBuf); gl.enableVertexAttribArray(uvLoc); gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0); }
            if (tanLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, tanBuf); gl.enableVertexAttribArray(tanLoc); gl.vertexAttribPointer(tanLoc, 3, gl.FLOAT, false, 0, 0); }
            if (bIdxLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, boneIdxBuf); gl.enableVertexAttribArray(bIdxLoc); gl.vertexAttribPointer(bIdxLoc, 4, gl.FLOAT, false, 0, 0); }
            if (bWLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, boneWBuf); gl.enableVertexAttribArray(bWLoc); gl.vertexAttribPointer(bWLoc, 4, gl.FLOAT, false, 0, 0); }

            this._bindVAO(null);

            cached = {
                vao,
                posBuf, normBuf, colBuf, uvBuf, tanBuf, boneIdxBuf, boneWBuf,
                buffers: [posBuf, normBuf, colBuf, uvBuf, tanBuf, boneIdxBuf, boneWBuf]
            };
            geometry._gpuCache.set(gl, cached);
            geometry._dirty = false;
            geometry._lastGL = gl;
            geometry._lastCached = cached;
            return cached;
        }

        _getOrCreateInstanceBuffers(instMesh) {
            const gl = this.gl;
            if (!instMesh._instBuffers) {
                instMesh._instBuffers = {
                    matBuf: gl.createBuffer(),
                    colBuf: gl.createBuffer()
                };
            }
            if (instMesh._instanceDirty) {
                gl.bindBuffer(gl.ARRAY_BUFFER, instMesh._instBuffers.matBuf);
                gl.bufferData(gl.ARRAY_BUFFER, instMesh.instanceMatrices, gl.DYNAMIC_DRAW);
                gl.bindBuffer(gl.ARRAY_BUFFER, instMesh._instBuffers.colBuf);
                gl.bufferData(gl.ARRAY_BUFFER, instMesh.instanceColors, gl.DYNAMIC_DRAW);
                instMesh._instanceDirty = false;
            }
            return instMesh._instBuffers;
        }

        _bindInstanceAttributes(prog, instBuffers) {
            const gl = this.gl;
            const c0 = gl.getAttribLocation(prog, "aInstCol0");
            const c1 = gl.getAttribLocation(prog, "aInstCol1");
            const c2 = gl.getAttribLocation(prog, "aInstCol2");
            const c3 = gl.getAttribLocation(prog, "aInstCol3");
            const ic = gl.getAttribLocation(prog, "aInstColor");

            gl.bindBuffer(gl.ARRAY_BUFFER, instBuffers.matBuf);
            const stride = 64;
            for (let k = 0; k < 4; k++) {
                const loc = [c0, c1, c2, c3][k];
                if (loc >= 0) {
                    gl.enableVertexAttribArray(loc);
                    gl.vertexAttribPointer(loc, 4, gl.FLOAT, false, stride, k * 16);
                    this._vertexAttribDivisor(loc, 1);
                }
            }
            if (ic >= 0) {
                gl.bindBuffer(gl.ARRAY_BUFFER, instBuffers.colBuf);
                gl.enableVertexAttribArray(ic);
                gl.vertexAttribPointer(ic, 4, gl.FLOAT, false, 0, 0);
                this._vertexAttribDivisor(ic, 1);
            }
        }

        _unbindInstanceAttributes(prog) {
            const gl = this.gl;
            const locs = [
                gl.getAttribLocation(prog, "aInstCol0"),
                gl.getAttribLocation(prog, "aInstCol1"),
                gl.getAttribLocation(prog, "aInstCol2"),
                gl.getAttribLocation(prog, "aInstCol3"),
                gl.getAttribLocation(prog, "aInstColor")
            ];
            for (const loc of locs) {
                if (loc >= 0) {
                    this._vertexAttribDivisor(loc, 0);
                    gl.disableVertexAttribArray(loc);
                }
            }
        }

        _isCulled(obj, camera) {
            if (!this.frustumCullingEnabled) return false;
            if (obj.frustumCulled === false) return false;
            if (obj.isSkybox || obj.isBoneHelper || obj.isParticleSystem) return false;
            const geo = obj.geometry;
            if (!geo) return false;
            if (!geo.boundingRadius) geo.computeBoundingSphere();

            const centerWorld = Mat4.transformPoint(
                obj.worldMatrix,
                geo.boundingCenter.x,
                geo.boundingCenter.y,
                geo.boundingCenter.z
            );
            const maxScale = Math.max(
                Math.abs(obj.scale.x || 1),
                Math.abs(obj.scale.y || 1),
                Math.abs(obj.scale.z || 1)
            );
            const radiusWorld = (geo.boundingRadius || 0.5) * maxScale * 1.15;
            return !this._frustum.intersectsSphere(centerWorld, radiusWorld);
        }

        _collectDrawableObjects(scene) {
            const list = [];
            const visit = (obj) => {
                if (!obj || !obj.visible) return;
                if (obj.isMesh || obj.isLine || obj.isPoints || obj.isSprite || obj.isParticleSystem || obj.isBoneHelper) {
                    list.push(obj);
                }
                if (Array.isArray(obj.children)) {
                    for (let i = 0; i < obj.children.length; i++) {
                        visit(obj.children[i]);
                    }
                }
            };
            for (let i = 0; i < scene.children.length; i++) {
                visit(scene.children[i]);
            }
            return list;
        }

        _renderShadowMap(scene) {
            const gl = this.gl;
            if (!this.shadowsEnabled) return;

            const dirLight = scene.lights.find((l) => l.type === "DirectionalLight" && l.castShadow);
            const lightPos = dirLight
                ? dirLight.position
                : { x: this.lightPosition[0], y: this.lightPosition[1], z: this.lightPosition[2] };
            const lightTarget = dirLight ? dirLight.target : { x: 0, y: 0, z: 0 };
            const bounds = (dirLight && dirLight.shadowBounds) || 8;

            const lightView = Mat4.lookAt(lightPos, lightTarget);
            const lightProj = Mat4.ortho(-bounds, bounds, -bounds, bounds, 0.5, 45);
            Mat4.multiplyInto(this._lightSpaceMatrix, lightProj, lightView);

            gl.bindFramebuffer(gl.FRAMEBUFFER, this._shadowFB);
            gl.viewport(0, 0, this.shadowMapSize, this.shadowMapSize);
            gl.clearColor(1, 1, 1, 1);
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

            gl.useProgram(this._shadowProg);
            gl.uniformMatrix4fv(this._shadowUniforms.lightSpaceMatrix, false, this._lightSpaceMatrix);

            const posLoc = gl.getAttribLocation(this._shadowProg, "aPosition");
            const bIdxLoc = gl.getAttribLocation(this._shadowProg, "aBoneIndices");
            const bWLoc = gl.getAttribLocation(this._shadowProg, "aBoneWeights");

            const drawables = this._collectDrawableObjects(scene);
            for (const obj of drawables) {
                if (!obj.isMesh || !obj.geometry || obj.castShadow === false) continue;
                const mat = obj.getEffectiveMaterial(scene.environment);
                if (mat.opacity < 0.99 || mat.transmission > 0.2) continue;

                const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
                this._bindVAO(gpuGeo.vao);

                if (posLoc >= 0) {
                    gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                    gl.enableVertexAttribArray(posLoc);
                    gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
                }

                const isSkinned = !!(obj.isSkinnedMesh && obj.skeleton);
                gl.uniform1i(this._shadowUniforms.isSkinned, isSkinned ? 1 : 0);
                if (isSkinned) {
                    if (bIdxLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.boneIdxBuf);
                        gl.enableVertexAttribArray(bIdxLoc);
                        gl.vertexAttribPointer(bIdxLoc, 4, gl.FLOAT, false, 0, 0);
                    }
                    if (bWLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.boneWBuf);
                        gl.enableVertexAttribArray(bWLoc);
                        gl.vertexAttribPointer(bWLoc, 4, gl.FLOAT, false, 0, 0);
                    }
                    if (this._shadowUniforms.boneMatrices) {
                        gl.uniformMatrix4fv(this._shadowUniforms.boneMatrices, false, obj.skeleton.boneMatrices);
                    }
                }

                gl.uniformMatrix4fv(this._shadowUniforms.model, false, obj.worldMatrix);

                if (obj.isInstancedMesh) {
                    const instBufs = this._getOrCreateInstanceBuffers(obj);
                    this._bindInstanceAttributes(this._shadowProg, instBufs);
                    gl.uniform1i(this._shadowUniforms.isInstanced, 1);
                    this._drawArraysInstanced(gl.TRIANGLES, 0, obj.geometry.vertexCount, obj.count);
                    this._unbindInstanceAttributes(this._shadowProg);
                } else {
                    gl.uniform1i(this._shadowUniforms.isInstanced, 0);
                    gl.drawArrays(gl.TRIANGLES, 0, obj.geometry.vertexCount);
                }
            }

            this._bindVAO(null);
            gl.bindFramebuffer(gl.FRAMEBUFFER, null);
        }

        _renderSkybox(scene, camera) {
            const gl = this.gl;
            const cubeTex = scene.background || scene.environment;
            if (!cubeTex) return;
            const glCube = cubeTex.upload(gl);
            if (!glCube) return;

            gl.depthFunc(gl.LEQUAL);
            gl.useProgram(this._skyProg);
            gl.uniformMatrix4fv(this._skyUniforms.view, false, camera.getViewMatrix());
            gl.uniformMatrix4fv(this._skyUniforms.projection, false, camera.getProjectionMatrix());

            gl.activeTexture(gl.TEXTURE5);
            gl.bindTexture(gl.TEXTURE_CUBE_MAP, glCube);
            if (this._skyUniforms.envMap) gl.uniform1i(this._skyUniforms.envMap, 5);

            gl.bindBuffer(gl.ARRAY_BUFFER, this._skyPosBuf);
            const posLoc = gl.getAttribLocation(this._skyProg, "aSkyPos");
            if (posLoc >= 0) {
                gl.enableVertexAttribArray(posLoc);
                gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
            }
            gl.drawArrays(gl.TRIANGLES, 0, this._skyVertexCount);
            gl.depthFunc(gl.LESS);
        }

        _uploadLights(scene) {
            const gl = this.gl;
            const u = this._uniforms;

            const dirLights = scene.lights.filter((l) => l.type === "DirectionalLight").slice(0, MAX_DIR_LIGHTS);
            const pointLights = scene.lights.filter((l) => l.type === "PointLight").slice(0, MAX_POINT_LIGHTS);
            const pointShadowLights = pointLights.filter((l) => l.castShadow).slice(0, MAX_POINT_SHADOW_LIGHTS);
            const spotLights = scene.lights.filter((l) => l.type === "SpotLight").slice(0, MAX_SPOT_LIGHTS);
            const hemiLights = scene.lights.filter((l) => l.type === "HemisphereLight").slice(0, MAX_DIR_LIGHTS);

            gl.uniform1i(u.dirLightCount, dirLights.length);
            if (dirLights.length > 0) {
                const dirs = new Float32Array(MAX_DIR_LIGHTS * 3);
                const cols = new Float32Array(MAX_DIR_LIGHTS * 3);
                for (let i = 0; i < dirLights.length; i++) {
                    const d = dirLights[i].getDirection();
                    const inten = dirLights[i].intensity !== undefined ? dirLights[i].intensity : 1.0;
                    dirs[i * 3] = d.x; dirs[i * 3 + 1] = d.y; dirs[i * 3 + 2] = d.z;
                    cols[i * 3] = (dirLights[i].color[0] || 1) * inten;
                    cols[i * 3 + 1] = (dirLights[i].color[1] || 1) * inten;
                    cols[i * 3 + 2] = (dirLights[i].color[2] || 1) * inten;
                }
                gl.uniform3fv(u.dirLightDirs, dirs);
                gl.uniform3fv(u.dirLightColors, cols);
            }

            gl.uniform1i(u.pointLightCount, pointLights.length);
            if (pointLights.length > 0) {
                const pos = new Float32Array(MAX_POINT_LIGHTS * 3);
                const cols = new Float32Array(MAX_POINT_LIGHTS * 3);
                const dists = new Float32Array(MAX_POINT_LIGHTS);
                const decays = new Float32Array(MAX_POINT_LIGHTS);
                for (let i = 0; i < pointLights.length; i++) {
                    const pl = pointLights[i];
                    const inten = pl.intensity !== undefined ? pl.intensity : 1.0;
                    pos[i * 3] = pl.position.x || 0;
                    pos[i * 3 + 1] = pl.position.y || 0;
                    pos[i * 3 + 2] = pl.position.z || 0;
                    cols[i * 3] = (pl.color[0] || 1) * inten;
                    cols[i * 3 + 1] = (pl.color[1] || 1) * inten;
                    cols[i * 3 + 2] = (pl.color[2] || 1) * inten;
                    dists[i] = pl.distance !== undefined ? pl.distance : 25.0;
                    decays[i] = pl.decay !== undefined ? pl.decay : 1.5;
                }
                gl.uniform3fv(u.pointLightPos, pos);
                gl.uniform3fv(u.pointLightColors, cols);
                gl.uniform1fv(u.pointLightDistances, dists);
                gl.uniform1fv(u.pointLightDecays, decays);
            }

            if (u.pointShadowLightCount) gl.uniform1i(u.pointShadowLightCount, pointShadowLights.length);
            if (pointShadowLights.length > 0 && u.pointShadowLightPos) {
                const psPos = new Float32Array(MAX_POINT_SHADOW_LIGHTS * 3);
                for (let i = 0; i < pointShadowLights.length; i++) {
                    psPos[i * 3] = pointShadowLights[i].position.x || 0;
                    psPos[i * 3 + 1] = pointShadowLights[i].position.y || 0;
                    psPos[i * 3 + 2] = pointShadowLights[i].position.z || 0;
                }
                gl.uniform3fv(u.pointShadowLightPos, psPos);
            }

            gl.uniform1i(u.spotLightCount, spotLights.length);
            if (spotLights.length > 0) {
                const pos = new Float32Array(MAX_SPOT_LIGHTS * 3);
                const dirs = new Float32Array(MAX_SPOT_LIGHTS * 3);
                const cols = new Float32Array(MAX_SPOT_LIGHTS * 3);
                const dists = new Float32Array(MAX_SPOT_LIGHTS);
                const decays = new Float32Array(MAX_SPOT_LIGHTS);
                const cosIn = new Float32Array(MAX_SPOT_LIGHTS);
                const cosOut = new Float32Array(MAX_SPOT_LIGHTS);
                for (let i = 0; i < spotLights.length; i++) {
                    const sl = spotLights[i];
                    const d = sl.getDirection();
                    const inten = sl.intensity !== undefined ? sl.intensity : 1.0;
                    const innerAng = sl.angle * (1 - sl.penumbra);
                    pos[i * 3] = sl.position.x || 0;
                    pos[i * 3 + 1] = sl.position.y || 0;
                    pos[i * 3 + 2] = sl.position.z || 0;
                    dirs[i * 3] = d.x; dirs[i * 3 + 1] = d.y; dirs[i * 3 + 2] = d.z;
                    cols[i * 3] = (sl.color[0] || 1) * inten;
                    cols[i * 3 + 1] = (sl.color[1] || 1) * inten;
                    cols[i * 3 + 2] = (sl.color[2] || 1) * inten;
                    dists[i] = sl.distance !== undefined ? sl.distance : 30.0;
                    decays[i] = sl.decay !== undefined ? sl.decay : 1.2;
                    cosIn[i] = Math.cos(innerAng);
                    cosOut[i] = Math.cos(sl.angle);
                }
                gl.uniform3fv(u.spotLightPos, pos);
                gl.uniform3fv(u.spotLightDirs, dirs);
                gl.uniform3fv(u.spotLightColors, cols);
                gl.uniform1fv(u.spotLightDistances, dists);
                gl.uniform1fv(u.spotLightDecays, decays);
                gl.uniform1fv(u.spotLightCosInner, cosIn);
                gl.uniform1fv(u.spotLightCosOuter, cosOut);
            }

            gl.uniform1i(u.hemiLightCount, hemiLights.length);
            if (hemiLights.length > 0) {
                const skyArr = new Float32Array(MAX_DIR_LIGHTS * 3);
                const gndArr = new Float32Array(MAX_DIR_LIGHTS * 3);
                const intArr = new Float32Array(MAX_DIR_LIGHTS);
                for (let i = 0; i < hemiLights.length; i++) {
                    const hl = hemiLights[i];
                    const sCol = hl.skyColor || hl.color || [0.65, 0.82, 1.0];
                    const gCol = hl.groundColor || [0.25, 0.22, 0.18];
                    skyArr[i * 3] = sCol[0] || 0.65;
                    skyArr[i * 3 + 1] = sCol[1] || 0.82;
                    skyArr[i * 3 + 2] = sCol[2] || 1.0;
                    gndArr[i * 3] = gCol[0] || 0.25;
                    gndArr[i * 3 + 1] = gCol[1] || 0.22;
                    gndArr[i * 3 + 2] = gCol[2] || 0.18;
                    intArr[i] = hl.intensity !== undefined ? hl.intensity : 0.75;
                }
                gl.uniform3fv(u.hemiSkyColors, skyArr);
                gl.uniform3fv(u.hemiGroundColors, gndArr);
                gl.uniform1fv(u.hemiIntensities, intArr);
            }
        }

        _uploadFog(scene) {
            const gl = this.gl;
            const u = this._uniforms;
            const fog = scene.fog;
            if (!fog) {
                gl.uniform1i(u.fogType, 0);
                return;
            }
            if (fog.type === "Fog") {
                gl.uniform1i(u.fogType, 1);
                gl.uniform3fv(u.fogColor, fog.color || [0.65, 0.78, 0.92]);
                gl.uniform1f(u.fogNear, fog.near !== undefined ? fog.near : 12);
                gl.uniform1f(u.fogFar, fog.far !== undefined ? fog.far : 45);
            } else if (fog.type === "FogExp2") {
                gl.uniform1i(u.fogType, 2);
                gl.uniform3fv(u.fogColor, fog.color || [0.65, 0.78, 0.92]);
                gl.uniform1f(u.fogDensity, fog.density !== undefined ? fog.density : 0.035);
            } else {
                gl.uniform1i(u.fogType, 0);
            }
        }

        _renderShaderMaterialObject(obj, camera, viewMat, projMat) {
            const gl = this.gl;
            const mat = obj.material;
            const prog = this._getOrCreateShaderMaterialProgram(mat);
            gl.useProgram(prog);

            const uModel = gl.getUniformLocation(prog, "uModel");
            const uView = gl.getUniformLocation(prog, "uView");
            const uProj = gl.getUniformLocation(prog, "uProjection");
            if (uModel) gl.uniformMatrix4fv(uModel, false, obj.worldMatrix);
            if (uView) gl.uniformMatrix4fv(uView, false, viewMat);
            if (uProj) gl.uniformMatrix4fv(uProj, false, projMat);

            let texUnit = 0;
            for (const key in mat.uniforms || {}) {
                const loc = gl.getUniformLocation(prog, key);
                if (!loc) continue;
                const val = mat.uniforms[key];
                if (typeof val === "number") gl.uniform1f(loc, val);
                else if (Array.isArray(val) && val.length === 2) gl.uniform2fv(loc, val);
                else if (Array.isArray(val) && val.length === 3) gl.uniform3fv(loc, val);
                else if (Array.isArray(val) && val.length === 4) gl.uniform4fv(loc, val);
                else if (val instanceof Float32Array && val.length === 16) gl.uniformMatrix4fv(loc, false, val);
                else if (val instanceof Texture) {
                    const glTex = val.upload(gl);
                    if (glTex) {
                        gl.activeTexture(gl.TEXTURE0 + texUnit);
                        gl.bindTexture(gl.TEXTURE_2D, glTex);
                        gl.uniform1i(loc, texUnit++);
                    }
                }
            }

            const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
            this._bindVAO(gpuGeo.vao);
            const posLoc = gl.getAttribLocation(prog, "aPosition");
            const uvLoc = gl.getAttribLocation(prog, "aUV");
            if (posLoc >= 0) {
                gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                gl.enableVertexAttribArray(posLoc);
                gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
            }
            if (uvLoc >= 0) {
                gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.uvBuf);
                gl.enableVertexAttribArray(uvLoc);
                gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0);
            }
            gl.drawArrays(gl.TRIANGLES, 0, obj.geometry.vertexCount);
            this._bindVAO(null);
        }

        _renderParticleSystem(ps, viewMat, projMat) {
            const particles = ps.getParticles();
            if (!particles || particles.length === 0) return;
            const gl = this.gl;
            const u = this._uniforms;

            gl.useProgram(this._program);
            gl.uniform1i(u.unlit, 1);
            gl.uniform1i(u.isBillboard, 1);
            gl.uniform1i(u.isInstanced, 0);
            gl.uniform1i(u.isSkinned, 0);
            gl.uniform1i(u.isPoints, 0);
            gl.uniform1f(u.emissiveIntensity, 1.0);
            gl.uniform3fv(u.emissive, [0, 0, 0]);
            gl.uniformMatrix4fv(u.view, false, viewMat);
            gl.uniformMatrix4fv(u.projection, false, projMat);

            const texObj = ps.material && ps.material.map;
            const glTex = texObj ? texObj.upload(gl) : null;
            gl.activeTexture(gl.TEXTURE0);
            gl.bindTexture(gl.TEXTURE_2D, glTex || this._whiteTex);
            gl.uniform1i(u.map, 0);
            gl.uniform1i(u.hasMap, glTex ? 1 : 0);

            const gpuGeo = this._getOrCreateGPUGeometry(ps.geometry);
            this._bindVAO(gpuGeo.vao);
            const posLoc = gl.getAttribLocation(this._program, "aPosition");
            const uvLoc = gl.getAttribLocation(this._program, "aUV");
            if (posLoc >= 0) {
                gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                gl.enableVertexAttribArray(posLoc);
                gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
            }
            if (uvLoc >= 0) {
                gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.uvBuf);
                gl.enableVertexAttribArray(uvLoc);
                gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0);
            }

            gl.depthMask(false);
            for (let i = 0; i < particles.length; i++) {
                const p = particles[i];
                const t = Math.max(0, Math.min(1, p.age / p.life));
                const r = ps.startColor[0] + (ps.endColor[0] - ps.startColor[0]) * t;
                const g = ps.startColor[1] + (ps.endColor[1] - ps.startColor[1]) * t;
                const b = ps.startColor[2] + (ps.endColor[2] - ps.startColor[2]) * t;
                const a = (ps.startColor[3] !== undefined ? ps.startColor[3] : 1) +
                          ((ps.endColor[3] !== undefined ? ps.endColor[3] : 0) - (ps.startColor[3] !== undefined ? ps.startColor[3] : 1)) * t;
                const sz = p.size * (1.0 - t * 0.35);

                Mat4.composeInto(_scratchM2, p.pos, { x: 0, y: 0, z: 0 }, { x: sz, y: sz, z: sz }, null);
                gl.uniformMatrix4fv(u.model, false, _scratchM2);
                gl.uniform3f(u.materialColor, r, g, b);
                gl.uniform1f(u.opacity, Math.max(0, a));
                gl.drawArrays(gl.TRIANGLES, 0, ps.geometry.vertexCount);
            }
            gl.depthMask(true);
            gl.uniform1i(u.isBillboard, 0);
            this._bindVAO(null);
        }

        _renderSceneDirect(scene, camera, skipShadowPass = false) {
            const gl = this.gl;
            if (!skipShadowPass) {
                this._renderShadowMap(scene);
            }

            scene.updateMatrixWorld(true);

            gl.viewport(0, 0, this.canvas.width, this.canvas.height);
            gl.clearColor(
                this.clearColor[0] !== undefined ? this.clearColor[0] : 0.05,
                this.clearColor[1] !== undefined ? this.clearColor[1] : 0.06,
                this.clearColor[2] !== undefined ? this.clearColor[2] : 0.10,
                this.clearColor[3] !== undefined ? this.clearColor[3] : 1.0
            );
            gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);

            const viewMat = camera.getViewMatrix();
            const projMat = camera.getProjectionMatrix();
            Mat4.multiplyInto(this._projViewMatrix, projMat, viewMat);
            this._frustum.setFromMatrix(this._projViewMatrix);

            this._renderSkybox(scene, camera);

            gl.useProgram(this._program);
            const u = this._uniforms;

            gl.uniformMatrix4fv(u.view, false, viewMat);
            gl.uniformMatrix4fv(u.projection, false, projMat);
            gl.uniformMatrix4fv(u.lightSpaceMatrix, false, this._lightSpaceMatrix);
            gl.uniform3f(u.cameraPos, camera.position.x || 0, camera.position.y || 0, camera.position.z || 0);
            gl.uniform3fv(u.ambientColor, scene.ambientColor || [0.22, 0.25, 0.32]);
            gl.uniform1i(u.shadowsEnabled, this.shadowsEnabled ? 1 : 0);
            if (u.sRGBOutput) gl.uniform1i(u.sRGBOutput, this.sRGBOutput ? 1 : 0);

            if (this.isWebGL2 && this._hasHardwareDepth && this._shadowDepthTex) {
                gl.activeTexture(gl.TEXTURE6);
                gl.bindTexture(gl.TEXTURE_2D, this._shadowDepthTex);
                if (u.shadowMap2DShadow) gl.uniform1i(u.shadowMap2DShadow, 6);
            }
            if (u.shadowMap2D) {
                gl.activeTexture(gl.TEXTURE7);
                gl.bindTexture(gl.TEXTURE_2D, this._shadowTex || this._whiteTex);
                gl.uniform1i(u.shadowMap2D, 7);
            }

            this._uploadLights(scene);
            this._uploadFog(scene);

            const drawables = this._collectDrawableObjects(scene);
            const opaque = [];
            const transparent = [];

            for (const obj of drawables) {
                if (obj.isSkybox) continue;
                if (this._isCulled(obj, camera)) continue;

                if (obj.isParticleSystem || obj.isSprite) {
                    transparent.push(obj);
                } else if (obj.isLine || obj.isPoints) {
                    if ((obj.opacity !== undefined ? obj.opacity : 1.0) < 0.999) transparent.push(obj);
                    else opaque.push(obj);
                } else if (obj.isBoneHelper) {
                    opaque.push(obj);
                } else if (obj.isMesh && obj.geometry) {
                    const mat = obj.getEffectiveMaterial(scene.environment);
                    if (mat.opacity < 0.999 || mat.transmission > 0.2) transparent.push(obj);
                    else opaque.push(obj);
                }
            }

            const renderSingle = (obj) => {
                if (obj.isParticleSystem) {
                    this._renderParticleSystem(obj, viewMat, projMat);
                    gl.useProgram(this._program);
                    return;
                }

                if (obj.isBoneHelper) {
                    const segGeo = obj.buildSegmentGeometry();
                    if (!segGeo) return;
                    const gpuGeo = this._getOrCreateGPUGeometry(segGeo);
                    gl.useProgram(this._program);
                    gl.uniform1i(u.unlit, 1);
                    gl.uniform1i(u.isInstanced, 0);
                    gl.uniform1i(u.isSkinned, 0);
                    gl.uniform1i(u.isBillboard, 0);
                    gl.uniform1i(u.isPoints, 0);
                    gl.uniform1i(u.hasMap, 0);
                    gl.uniform1i(u.hasNormalMap, 0);
                    gl.uniform1i(u.hasRoughnessMap, 0);
                    gl.uniform1i(u.hasAOMap, 0);
                    gl.uniform1i(u.hasEnvMap, 0);
                    gl.uniform1f(u.opacity, 1.0);
                    gl.uniform1f(u.emissiveIntensity, 1.0);
                    gl.uniform3fv(u.emissive, [0, 0, 0]);
                    gl.uniform3f(u.materialColor, obj.color[0] || 0.15, obj.color[1] || 0.95, obj.color[2] || 0.55);
                    gl.uniformMatrix4fv(u.model, false, Mat4.identity(_scratchM1));

                    this._bindVAO(gpuGeo.vao);
                    const posLoc = gl.getAttribLocation(this._program, "aPosition");
                    const colLoc = gl.getAttribLocation(this._program, "aColor");
                    if (posLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                        gl.enableVertexAttribArray(posLoc);
                        gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
                    }
                    if (colLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.colBuf);
                        gl.enableVertexAttribArray(colLoc);
                        gl.vertexAttribPointer(colLoc, 4, gl.FLOAT, false, 0, 0);
                    }
                    gl.disable(gl.DEPTH_TEST);
                    gl.drawArrays(gl.LINES, 0, segGeo.vertexCount);
                    gl.enable(gl.DEPTH_TEST);
                    this._bindVAO(null);
                    segGeo.dispose(gl);
                    return;
                }

                if (obj.isLine || obj.isPoints) {
                    const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
                    gl.useProgram(this._program);
                    gl.uniform1i(u.unlit, 1);
                    gl.uniform1i(u.isInstanced, 0);
                    gl.uniform1i(u.isSkinned, 0);
                    gl.uniform1i(u.isBillboard, 0);
                    gl.uniform1i(u.isPoints, obj.isPoints ? 1 : 0);
                    gl.uniform1f(u.pointSize, obj.size || 6.0);
                    gl.uniform1i(u.hasMap, 0);
                    gl.uniform1i(u.hasNormalMap, 0);
                    gl.uniform1i(u.hasRoughnessMap, 0);
                    gl.uniform1i(u.hasAOMap, 0);
                    gl.uniform1i(u.hasEnvMap, 0);
                    gl.uniform1f(u.opacity, obj.opacity !== undefined ? obj.opacity : 1.0);
                    gl.uniform1f(u.emissiveIntensity, 1.0);
                    gl.uniform3fv(u.emissive, [0, 0, 0]);
                    gl.uniform3f(u.materialColor, obj.color[0] || 1, obj.color[1] || 1, obj.color[2] || 1);
                    gl.uniformMatrix4fv(u.model, false, obj.worldMatrix);

                    this._bindVAO(gpuGeo.vao);
                    const posLoc = gl.getAttribLocation(this._program, "aPosition");
                    const colLoc = gl.getAttribLocation(this._program, "aColor");
                    if (posLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                        gl.enableVertexAttribArray(posLoc);
                        gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
                    }
                    if (colLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.colBuf);
                        gl.enableVertexAttribArray(colLoc);
                        gl.vertexAttribPointer(colLoc, 4, gl.FLOAT, false, 0, 0);
                    }
                    gl.drawArrays(obj.isPoints ? gl.POINTS : gl.LINES, 0, obj.geometry.vertexCount);
                    this._bindVAO(null);
                    return;
                }

                if (obj.isSprite) {
                    const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
                    gl.useProgram(this._program);
                    gl.uniform1i(u.unlit, 1);
                    gl.uniform1i(u.isBillboard, 1);
                    gl.uniform1i(u.isInstanced, 0);
                    gl.uniform1i(u.isSkinned, 0);
                    gl.uniform1i(u.isPoints, 0);
                    gl.uniform1f(u.emissiveIntensity, 1.0);
                    gl.uniform3fv(u.emissive, [0, 0, 0]);
                    gl.uniformMatrix4fv(u.model, false, obj.worldMatrix);
                    gl.uniform3f(u.materialColor, obj.color[0] || 1, obj.color[1] || 1, obj.color[2] || 1);
                    gl.uniform1f(u.opacity, obj.opacity !== undefined ? obj.opacity : 1.0);

                    const glTex = obj.texture ? obj.texture.upload(gl) : null;
                    gl.activeTexture(gl.TEXTURE0);
                    gl.bindTexture(gl.TEXTURE_2D, glTex || this._whiteTex);
                    gl.uniform1i(u.map, 0);
                    gl.uniform1i(u.hasMap, glTex ? 1 : 0);

                    this._bindVAO(gpuGeo.vao);
                    const posLoc = gl.getAttribLocation(this._program, "aPosition");
                    const uvLoc = gl.getAttribLocation(this._program, "aUV");
                    if (posLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf);
                        gl.enableVertexAttribArray(posLoc);
                        gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0);
                    }
                    if (uvLoc >= 0) {
                        gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.uvBuf);
                        gl.enableVertexAttribArray(uvLoc);
                        gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0);
                    }
                    gl.drawArrays(gl.TRIANGLES, 0, obj.geometry.vertexCount);
                    gl.uniform1i(u.isBillboard, 0);
                    this._bindVAO(null);
                    return;
                }

                const mat = obj.getEffectiveMaterial(scene.environment);
                if (mat.isShaderMaterial) {
                    this._renderShaderMaterialObject(obj, camera, viewMat, projMat);
                    gl.useProgram(this._program);
                    return;
                }

                gl.useProgram(this._program);
                const gpuGeo = this._getOrCreateGPUGeometry(obj.geometry);
                this._bindVAO(gpuGeo.vao);

                const posLoc = gl.getAttribLocation(this._program, "aPosition");
                const normLoc = gl.getAttribLocation(this._program, "aNormal");
                const colLoc = gl.getAttribLocation(this._program, "aColor");
                const uvLoc = gl.getAttribLocation(this._program, "aUV");
                const tanLoc = gl.getAttribLocation(this._program, "aTangent");
                const bIdxLoc = gl.getAttribLocation(this._program, "aBoneIndices");
                const bWLoc = gl.getAttribLocation(this._program, "aBoneWeights");

                if (posLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.posBuf); gl.enableVertexAttribArray(posLoc); gl.vertexAttribPointer(posLoc, 3, gl.FLOAT, false, 0, 0); }
                if (normLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.normBuf); gl.enableVertexAttribArray(normLoc); gl.vertexAttribPointer(normLoc, 3, gl.FLOAT, false, 0, 0); }
                if (colLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.colBuf); gl.enableVertexAttribArray(colLoc); gl.vertexAttribPointer(colLoc, 4, gl.FLOAT, false, 0, 0); }
                if (uvLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.uvBuf); gl.enableVertexAttribArray(uvLoc); gl.vertexAttribPointer(uvLoc, 2, gl.FLOAT, false, 0, 0); }
                if (tanLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.tanBuf); gl.enableVertexAttribArray(tanLoc); gl.vertexAttribPointer(tanLoc, 3, gl.FLOAT, false, 0, 0); }

                const isSkinned = !!(obj.isSkinnedMesh && obj.skeleton);
                gl.uniform1i(u.isSkinned, isSkinned ? 1 : 0);
                if (isSkinned) {
                    if (bIdxLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.boneIdxBuf); gl.enableVertexAttribArray(bIdxLoc); gl.vertexAttribPointer(bIdxLoc, 4, gl.FLOAT, false, 0, 0); }
                    if (bWLoc >= 0) { gl.bindBuffer(gl.ARRAY_BUFFER, gpuGeo.boneWBuf); gl.enableVertexAttribArray(bWLoc); gl.vertexAttribPointer(bWLoc, 4, gl.FLOAT, false, 0, 0); }
                    if (u.boneMatrices) {
                        gl.uniformMatrix4fv(u.boneMatrices, false, obj.skeleton.boneMatrices);
                    }
                }

                gl.uniformMatrix4fv(u.model, false, obj.worldMatrix);
                gl.uniformMatrix4fv(u.normalMatrix, false, Mat4.normalMatrixInto(_scratchM1, obj.worldMatrix));

                gl.uniform1i(u.unlit, mat.unlit ? 1 : 0);
                gl.uniform1i(u.isBillboard, 0);
                gl.uniform1i(u.isPoints, 0);
                gl.uniform3f(u.materialColor, mat.color[0] || 1, mat.color[1] || 1, mat.color[2] || 1);
                gl.uniform3fv(u.emissive, mat.emissive || [0, 0, 0]);
                gl.uniform1f(u.emissiveIntensity, mat.emissiveIntensity !== undefined ? mat.emissiveIntensity : 1.0);
                gl.uniform1f(u.opacity, mat.opacity !== undefined ? mat.opacity : 1.0);
                gl.uniform1f(u.roughness, mat.roughness !== undefined ? mat.roughness : 0.45);
                gl.uniform1f(u.metalness, mat.metalness !== undefined ? mat.metalness : 0.15);
                gl.uniform1f(u.specular, mat.specular !== undefined ? mat.specular : 0.65);
                gl.uniform1f(u.shininess, mat.shininess !== undefined ? mat.shininess : 32.0);
                if (u.clearcoat) gl.uniform1f(u.clearcoat, mat.clearcoat || 0.0);
                if (u.clearcoatRoughness) gl.uniform1f(u.clearcoatRoughness, mat.clearcoatRoughness || 0.08);
                if (u.ior) gl.uniform1f(u.ior, mat.ior || 1.5);
                if (u.transmission) gl.uniform1f(u.transmission, mat.transmission || 0.0);
                if (u.thickness) gl.uniform1f(u.thickness, mat.thickness || 0.5);
                gl.uniform1f(u.normalScale, mat.normalScale !== undefined ? mat.normalScale : 1.0);
                if (u.aoIntensity) gl.uniform1f(u.aoIntensity, mat.aoMapIntensity !== undefined ? mat.aoMapIntensity : 1.0);
                gl.uniform1f(u.envMapIntensity, mat.envMapIntensity !== undefined ? mat.envMapIntensity : 0.65);
                gl.uniform1i(u.receiveShadow, obj.receiveShadow !== false ? 1 : 0);

                const glMap = mat.map ? mat.map.upload(gl) : null;
                gl.activeTexture(gl.TEXTURE0);
                gl.bindTexture(gl.TEXTURE_2D, glMap || this._whiteTex);
                gl.uniform1i(u.map, 0);
                gl.uniform1i(u.hasMap, glMap ? 1 : 0);

                const glNorm = mat.normalMap ? mat.normalMap.upload(gl) : null;
                gl.activeTexture(gl.TEXTURE1);
                gl.bindTexture(gl.TEXTURE_2D, glNorm || this._flatNormalTex);
                gl.uniform1i(u.normalMap, 1);
                gl.uniform1i(u.hasNormalMap, glNorm ? 1 : 0);

                const glRough = mat.roughnessMap ? mat.roughnessMap.upload(gl) : null;
                gl.activeTexture(gl.TEXTURE2);
                gl.bindTexture(gl.TEXTURE_2D, glRough || this._whiteTex);
                if (u.roughnessMap) gl.uniform1i(u.roughnessMap, 2);
                if (u.hasRoughnessMap) gl.uniform1i(u.hasRoughnessMap, glRough ? 1 : 0);

                const glAO = mat.aoMap ? mat.aoMap.upload(gl) : null;
                gl.activeTexture(gl.TEXTURE3);
                gl.bindTexture(gl.TEXTURE_2D, glAO || this._whiteTex);
                if (u.aoMap) gl.uniform1i(u.aoMap, 3);
                if (u.hasAOMap) gl.uniform1i(u.hasAOMap, glAO ? 1 : 0);

                const glEnv = mat.envMap ? mat.envMap.upload(gl) : null;
                gl.activeTexture(gl.TEXTURE5);
                gl.bindTexture(gl.TEXTURE_CUBE_MAP, glEnv || this._fallbackCubeTex);
                gl.uniform1i(u.envMap, 5);
                gl.uniform1i(u.hasEnvMap, glEnv ? 1 : 0);

                const drawMode = (mat.base && mat.base.wireframe) ? gl.LINES : gl.TRIANGLES;

                if (obj.isInstancedMesh) {
                    const instBufs = this._getOrCreateInstanceBuffers(obj);
                    this._bindInstanceAttributes(this._program, instBufs);
                    gl.uniform1i(u.isInstanced, 1);
                    this._drawArraysInstanced(drawMode, 0, obj.geometry.vertexCount, obj.count);
                    this._unbindInstanceAttributes(this._program);
                } else {
                    gl.uniform1i(u.isInstanced, 0);
                    gl.drawArrays(drawMode, 0, obj.geometry.vertexCount);
                }

                this._bindVAO(null);
            };

            for (const obj of opaque) renderSingle(obj);

            transparent.sort((a, b) => {
                const pa = a.getWorldPosition(), pb = b.getWorldPosition();
                const da = Vec3.lengthSq(Vec3.sub(pa, camera.position));
                const db = Vec3.lengthSq(Vec3.sub(pb, camera.position));
                return db - da;
            });
            for (const obj of transparent) renderSingle(obj);
        }

        render(scene, camera) {
            this.gl.bindFramebuffer(this.gl.FRAMEBUFFER, null);
            this._renderSceneDirect(scene, camera, false);
        }

        dispose() {
            const gl = this.gl;
            if (this._program) gl.deleteProgram(this._program);
            if (this._skyProg) gl.deleteProgram(this._skyProg);
            if (this._shadowProg) gl.deleteProgram(this._shadowProg);
            if (this._dnProg) gl.deleteProgram(this._dnProg);
            if (this._skyPosBuf) gl.deleteBuffer(this._skyPosBuf);
            if (this._whiteTex) gl.deleteTexture(this._whiteTex);
            if (this._flatNormalTex) gl.deleteTexture(this._flatNormalTex);
            if (this._fallbackCubeTex) gl.deleteTexture(this._fallbackCubeTex);
            if (this._shadowFB) gl.deleteFramebuffer(this._shadowFB);
            if (this._shadowTex) gl.deleteTexture(this._shadowTex);
            if (this._shadowDepthTex) gl.deleteTexture(this._shadowDepthTex);
            if (this._shadowDummyColor) gl.deleteTexture(this._shadowDummyColor);
            if (this._shadowRB) gl.deleteRenderbuffer(this._shadowRB);
            if (this._dnFB) gl.deleteFramebuffer(this._dnFB);
            if (this._dnTex) gl.deleteTexture(this._dnTex);
            if (this._dnRB) gl.deleteRenderbuffer(this._dnRB);
        }
    }

    const Micro3D = {
        version: "7.1.0",
        Vec3,
        Mat4,
        Quaternion,
        CatmullRomCurve3,
        Shape,
        Frustum,
        Object3D,
        Group,
        LOD,
        WebGLRenderTarget,
        CompressedTextureLoader,
        Texture,
        CubeTexture,
        PMREMGenerator,
        Skybox,
        Fog,
        FogExp2,
        Material,
        MeshBasicMaterial,
        MeshStandardMaterial,
        MeshPhysicalMaterial,
        ShaderMaterial,
        Light,
        DirectionalLight,
        PointLight,
        SpotLight,
        HemisphereLight,
        Bone,
        Skeleton,
        AnimationClip,
        AnimationMixer,
        Geometry,
        BoxGeometry,
        SphereGeometry,
        CylinderGeometry,
        ConeGeometry,
        PlaneGeometry,
        TorusGeometry,
        TubeGeometry,
        LatheGeometry,
        ExtrudeGeometry,
        ModelBuilder,
        OBJLoader,
        GLTFLoader,
        Scene,
        PerspectiveCamera,
        Mesh,
        SkinnedMesh,
        BoneHelper,
        Line,
        Points,
        Sprite,
        InstancedMesh,
        AudioListener,
        PositionalAudio,
        Raycaster,
        ParticleSystem,
        AABB,
        SphereCollider,
        RigidBody,
        PhysicsWorld,
        OrbitControls,
        PostPass,
        BloomPass,
        VignettePass,
        ToneMappingPass,
        FXAAPass,
        SSAOPass,
        EffectComposer,
        WebGLRenderer
    };

    if (typeof module !== "undefined" && module.exports) {
        module.exports = Micro3D;
    }
    global.Micro3D = Micro3D;
})(typeof window !== "undefined" ? window : globalThis);
