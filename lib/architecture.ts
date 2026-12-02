/**
 * Shared, versioned contract between the deterministic reconstruction engine
 * (architectural_cv/) and the Three.js renderer.
 *
 * Coordinate system (single, shared by every object):
 *   blueprint X -> world X
 *   blueprint Y -> world Z (image-up is +Z)
 *   height      -> world Y
 * Units are metres unless stated otherwise.
 */

export type Point2 = [number, number];
export type Point3 = [number, number, number];

export type RoomType =
  | 'bedroom'
  | 'living'
  | 'dining'
  | 'kitchen'
  | 'bathroom'
  | 'toilet'
  | 'utility'
  | 'balcony'
  | 'porch'
  | 'hallway'
  | 'store'
  | 'unknown';

export type WallKind = 'exterior' | 'interior';

export interface ScaleInfo {
  metersPerPixel: number;
  source: 'ocr-area' | 'ocr-dimension' | 'gfa' | 'manual' | 'estimated';
  confidence: number;
  candidates: Array<{ source: string; metersPerPixel: number; evidence: string }>;
  note?: string;
}

export interface SourceInfo {
  width: number;
  height: number;
  workingWidth: number;
  workingHeight: number;
  crop: [number, number, number, number]; // working-pixel crop used for the building
  downscale: number; // original px / working px
}

export interface Wall {
  id: string;
  start: Point2;
  end: Point2;
  thickness: number;
  height: number;
  kind: WallKind;
  confidence: number;
  supportingPixels: number;
  sourcePixels: [Point2, Point2];
}

export interface Door {
  id: string;
  wallId: string;
  center: Point2;
  width: number;
  height: number;
  hinge: 'left' | 'right';
  swing: 'in' | 'out';
  confidence: number;
  /** distance from wall.start to the opening centre, in metres */
  alongWall: number;
  evidence: string[];
  /** stable detector candidate ID used by the 2D correction editor */
  sourceCandidateId?: string;
}

export interface Window {
  id: string;
  wallId: string;
  center: Point2;
  width: number;
  height: number;
  sillHeight: number;
  divisions: number;
  confidence: number;
  alongWall: number;
  evidence: string[];
  /** stable detector candidate ID used by the 2D correction editor */
  sourceCandidateId?: string;
}

export interface Room {
  id: string;
  name: string;
  type: RoomType;
  polygon: Point2[];
  width: number;
  length: number;
  area: number;
  centroid: Point2;
  wallIds: string[];
  doorIds: string[];
  windowIds: string[];
  confidence: number;
  labelSource: 'ocr' | 'heuristic' | 'manual';
  areaSource?: string;
}

export type FurnitureType =
  | 'bed'
  | 'wardrobe'
  | 'nightstand'
  | 'dressing_table'
  | 'study_table'
  | 'sofa'
  | 'coffee_table'
  | 'tv_unit'
  | 'television'
  | 'rug'
  | 'plant'
  | 'dining_table'
  | 'dining_chair'
  | 'storage_unit'
  | 'kitchen_counter'
  | 'refrigerator'
  | 'sink'
  | 'stove'
  | 'toilet'
  | 'washbasin'
  | 'shower'
  | 'mirror'
  | 'bathroom_storage'
  | 'washing_machine'
  | 'utility_sink'
  | 'ceiling_light';

export interface FurnitureItem {
  id: string;
  roomId: string;
  type: FurnitureType;
  position: Point3; // centre, floor-relative y
  rotation: number; // radians around world Y
  size: Point3; // width (x), height (y), depth (z)
  material: string;
  confidence: number;
}

export type CheckStatus = 'PASS' | 'FAIL' | 'WARNING' | 'NEEDS INFORMATION' | 'NOT APPLICABLE' | 'UNABLE TO VERIFY';

export interface GeometryCheck {
  id: string;
  label: string;
  status: CheckStatus;
  detail: string;
  value?: number | string;
  limit?: number | string;
  source?: string;
}

export interface GeometryValidation {
  status: 'valid' | 'valid-with-warnings' | 'invalid';
  checks: GeometryCheck[];
  errors: string[];
  warnings: string[];
}

export interface ComplianceResult {
  id: string;
  label: string;
  status: CheckStatus;
  detail: string;
  value?: number | string;
  limit?: number | string;
  source?: string;
  clause?: string;
}

export interface ComplianceReport {
  status: 'preliminary';
  results: ComplianceResult[];
  note: string;
  inputs: Record<string, number | string | null>;
}

export interface StageMetrics {
  stage: string;
  elapsedMs: number;
  produced: number;
  rejected: number;
  confidence?: number;
  detail?: string;
}

export interface DetectionSummary {
  walls: number;
  rooms: number;
  doors: number;
  windows: number;
  furniture: number;
  rejectedWalls: number;
  rejectedDoors: number;
  rejectedWindows: number;
  meanConfidence: number;
}

export interface DebugArtifact {
  key: string;
  label: string;
  path: string;
}

export interface ArchitectureModel {
  schemaVersion: 1;
  engine: string;
  units: 'm';
  coordinateSystem: 'x=east, y=up, z=north';
  source: SourceInfo;
  scale: ScaleInfo;
  footprint: Point2[];
  wallThickness: { exterior: number; interior: number };
  walls: Wall[];
  rooms: Room[];
  doors: Door[];
  windows: Window[];
  furniture: FurnitureItem[];
  detection: DetectionSummary;
  validation: GeometryValidation;
  compliance: ComplianceReport;
  stages: StageMetrics[];
  debugArtifacts: DebugArtifact[];
  uncertainOpenings: Array<{ id: string; wallId: string; center: Point2; widthPx: number; reason: string }>;
}

/** Manual corrections produced by the 2D editor and replayed by the engine. */
export interface ArchitectureCorrections {
  rooms?: Array<{
    roomId: string;
    name?: string;
    type?: RoomType;
  }>;
  openings?: Array<{
    id: string;
    decision: 'accept' | 'reject';
    kind?: 'door' | 'window';
  }>;
}

export interface ManualScaleOptions {
  metersPerPixel?: number;
  buildingWidthM?: number;
  wallHeightM?: number;
}
