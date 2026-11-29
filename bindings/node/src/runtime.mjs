import { native } from './_addon.mjs';
import { defaultRegistry } from './models.mjs';

export function capabilities() {
  return native.capabilities();
}

export function hardwareProfile() {
  return native.hardwareProfile();
}

export function recommendModel(kind, model = 'auto', quant = 'auto') {
  return defaultRegistry.recommend(kind, model, quant);
}

export function listDevices() {
  return native.listDevices();
}

export function listAudioDevices(capture = true) {
  return native.listAudioDevices(capture);
}
