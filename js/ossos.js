// Mexer nos ossos por fora da animação: girar, cinemática de dois ossos e devolver ao lugar (do Zecker)
import * as T from 'three';
import { clamp } from './base.js';
const V = () => new T.Vector3(), a = V(), b = V(), c = V(), d = V(), e = V(), f = V(), q1 = new T.Quaternion(), q2 = new T.Quaternion(), q3 = new T.Quaternion();
let dono = []; export const comDono = l => { dono = l; }; export const guardaO = o => { const v = o.userData.sv ||= { q: new T.Quaternion(), p: V(), on: false }; if (!v.on) { v.on = true; v.q.copy(o.quaternion); v.p.copy(o.position); dono.push(o); } };
export const devolve = l => { for (const o of l) { const v = o.userData.sv; o.quaternion.copy(v.q); o.position.copy(v.p); v.on = false; } l.length = 0; };
export const gira = (o, q) => { guardaO(o); o.parent.getWorldQuaternion(q2); o.getWorldQuaternion(q3); q3.premultiply(q); o.quaternion.copy(q2.invert().multiply(q3)); o.updateWorldMatrix(false, true); };
const poeQ = (o, q) => { guardaO(o); o.parent.getWorldQuaternion(q2); o.quaternion.copy(q2.invert().multiply(q)); o.updateWorldMatrix(false, true); };
const P = (o, v) => v.setFromMatrixPosition(o.matrixWorld);
export function ik(A, B, C, alvo, polo, w) { P(A, a); P(B, b); P(C, c); const l1 = a.distanceTo(b), l2 = b.distanceTo(c); f.copy(c).lerp(alvo, w); d.copy(f).sub(a); const L = clamp(d.length(), Math.abs(l1 - l2) + .01, l1 + l2 - .002); d.normalize(); f.copy(a).addScaledVector(d, L); e.copy(b).sub(a).normalize().lerp(polo, w); e.addScaledVector(d, -e.dot(d)).normalize(); const co = clamp((l1 * l1 + L * L - l2 * l2) / (2 * l1 * L), -1, 1); const jo = e.multiplyScalar(Math.sqrt(1 - co * co) * l1).addScaledVector(d, co * l1).add(a).clone(); q1.setFromUnitVectors(b.sub(a).normalize(), c.copy(jo).sub(a).normalize()); gira(A, q1); P(B, b); P(C, c); q1.setFromUnitVectors(c.sub(b).normalize(), d.copy(f).sub(b).normalize()); gira(B, q1); }
