/**
 * Compact architecture inspector, scale calibrator, compliance report and 2D
 * correction editor. It only edits the structured model inputs; the renderer
 * never reads pixels from this UI.
 */

import { useMemo, useState } from "react";
import {
  AlertTriangle,
  Bug,
  CheckCircle2,
  Ruler,
  SlidersHorizontal,
} from "lucide-react";
import type {
  ArchitectureCorrections,
  ArchitectureModel,
  ManualScaleOptions,
  Point2,
  RoomType,
} from "../lib/architecture";

type Props = {
  model: ArchitectureModel | null;
  sourceImage?: string | null;
  scaleOptions: ManualScaleOptions;
  corrections: ArchitectureCorrections;
  isProcessing: boolean;
  onScaleChange: (next: ManualScaleOptions) => void;
  onCorrectionsChange: (next: ArchitectureCorrections) => void;
  onRegenerate: () => void;
};

const ROOM_TYPES: RoomType[] = [
  "bedroom", "living", "dining", "kitchen", "bathroom", "toilet",
  "utility", "balcony", "porch", "hallway", "store", "unknown",
];

type PlanProjection = {
  toPixel: (point: Point2) => Point2;
};

function usePlanProjection(model: ArchitectureModel | null): PlanProjection | null {
  return useMemo(() => {
    if (!model || !model.walls.length) return null;
    const mpp = model.scale.metersPerPixel;
    if (!Number.isFinite(mpp) || mpp <= 0) return null;
    const wall = model.walls[0];
    const originX = wall.sourcePixels[0][0] - wall.start[0] / mpp;
    const originY = wall.sourcePixels[0][1] + wall.start[1] / mpp;
    const crop = model.source.crop;
    const pad = Math.round(0.1 * Math.max(crop[2] - crop[0], crop[3] - crop[1]));
    const offsetX = Math.max(0, crop[0] - pad);
    const offsetY = Math.max(0, crop[1] - pad);
    return {
      toPixel: ([x, z]: Point2): Point2 => [
        offsetX + originX + x / mpp,
        offsetY + originY - z / mpp,
      ],
    };
  }, [model]);
}

function statusClass(status: string) {
  if (status === "PASS" || status === "valid") return "is-pass";
  if (status === "FAIL" || status === "invalid") return "is-fail";
  return "is-warning";
}

function ArchitectureTools({
  model,
  sourceImage,
  scaleOptions,
  corrections,
  isProcessing,
  onScaleChange,
  onCorrectionsChange,
  onRegenerate,
}: Props) {
  const [openSection, setOpenSection] = useState<"plan" | "checks" | "debug">("plan");
  const projection = usePlanProjection(model);
  const openingRows = useMemo(() => {
    if (!model) return [];
    const rows = [
      ...model.doors.map((item) => ({
        id: item.sourceCandidateId ?? item.id,
        kind: "door" as const,
        width: item.width,
        reason: "detected door",
      })),
      ...model.windows.map((item) => ({
        id: item.sourceCandidateId ?? item.id,
        kind: "window" as const,
        width: item.width,
        reason: "detected window",
      })),
      ...model.uncertainOpenings.map((item) => ({
        id: item.id,
        kind: "door" as const,
        width: null,
        reason: item.reason,
      })),
    ];
    const seen = new Set<string>();
    return rows.filter((row) => {
      if (seen.has(row.id)) return false;
      seen.add(row.id);
      return true;
    });
  }, [model]);

  const setScale = (patch: ManualScaleOptions) => {
    onScaleChange({ ...scaleOptions, ...patch });
  };

  const setRoomCorrection = (roomId: string, patch: { name?: string; type?: RoomType }) => {
    const others = (corrections.rooms ?? []).filter((item) => item.roomId !== roomId);
    onCorrectionsChange({
      ...corrections,
      rooms: [...others, { roomId, ...patch }],
    });
  };

  const setOpeningCorrection = (
    id: string,
    decision: "accept" | "reject",
    kind?: "door" | "window",
  ) => {
    const others = (corrections.openings ?? []).filter((item) => item.id !== id);
    onCorrectionsChange({
      ...corrections,
      openings: [...others, { id, decision, kind }],
    });
  };

  const roomCorrection = (roomId: string) =>
    (corrections.rooms ?? []).find((item) => item.roomId === roomId);
  const openingCorrection = (id: string) =>
    (corrections.openings ?? []).find((item) => item.id === id);

  const hasCorrections =
    (corrections.rooms?.length ?? 0) > 0 || (corrections.openings?.length ?? 0) > 0;
  const hasScale =
    scaleOptions.metersPerPixel !== undefined ||
    scaleOptions.buildingWidthM !== undefined ||
    scaleOptions.wallHeightM !== undefined;

  return (
    <section className="architecture-tools" aria-label="Architecture tools">
      <div className="architecture-tabs" role="tablist">
        <button
          type="button"
          role="tab"
          aria-selected={openSection === "plan"}
          className={openSection === "plan" ? "is-active" : ""}
          onClick={() => setOpenSection("plan")}
        >
          <SlidersHorizontal size={13} /> Plan & scale
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={openSection === "checks"}
          className={openSection === "checks" ? "is-active" : ""}
          onClick={() => setOpenSection("checks")}
        >
          <CheckCircle2 size={13} /> Validation &amp; rules
        </button>
        <button
          type="button"
          role="tab"
          aria-selected={openSection === "debug"}
          className={openSection === "debug" ? "is-active" : ""}
          onClick={() => setOpenSection("debug")}
        >
          <Bug size={13} /> Debug
        </button>
        <span className="architecture-engine">
          {model ? model.engine : "Waiting for reconstruction"}
        </span>
      </div>

      {openSection === "plan" && (
        <div className="architecture-body plan-layout">
          <div className="plan-canvas">
            {model && projection && sourceImage ? (
              <svg
                viewBox={`0 0 ${model.source.width} ${model.source.height}`}
                preserveAspectRatio="xMidYMid meet"
                role="img"
                aria-label="Detected plan overlay with editable rooms and openings"
              >
                <image href={sourceImage} x="0" y="0" width={model.source.width} height={model.source.height} />
                {model.rooms.map((room) => (
                  <polygon
                    key={room.id}
                    points={room.polygon
                      .map((point) => projection.toPixel(point).join(","))
                      .join(" ")}
                    className="plan-room"
                  />
                ))}
                {model.doors.map((door) => {
                  const [x, y] = projection.toPixel(door.center);
                  return <circle key={door.id} cx={x} cy={y} r={Math.max(4, model.source.width * 0.006)} className="plan-door" />;
                })}
                {model.windows.map((window) => {
                  const [x, y] = projection.toPixel(window.center);
                  return <circle key={window.id} cx={x} cy={y} r={Math.max(4, model.source.width * 0.006)} className="plan-window" />;
                })}
                {model.uncertainOpenings.map((opening) => {
                  const [x, y] = projection.toPixel(opening.center);
                  return (
                    <circle
                      key={opening.id}
                      cx={x}
                      cy={y}
                      r={Math.max(5, model.source.width * 0.008)}
                      className={
                        openingCorrection(opening.id)?.decision === "accept"
                          ? "plan-uncertain is-accepted"
                          : "plan-uncertain"
                      }
                    />
                  );
                })}
              </svg>
            ) : (
              <p className="architecture-empty">Generate a plan to edit its detected rooms and openings.</p>
            )}
            <div className="plan-legend">
              <span><i className="legend-door" /> Door</span>
              <span><i className="legend-window" /> Window</span>
              <span><i className="legend-uncertain" /> Needs review</span>
            </div>
          </div>

          <div className="architecture-fields">
            <div className="scale-grid">
              <label>
                <span><Ruler size={12} /> m / pixel</span>
                <input
                  type="number"
                  min="0.0001"
                  max="10"
                  step="0.00001"
                  value={scaleOptions.metersPerPixel ?? ""}
                  placeholder={model ? String(model.scale.metersPerPixel) : "Auto"}
                  onChange={(event) =>
                    setScale({
                      metersPerPixel: event.target.value
                        ? Number(event.target.value)
                        : undefined,
                    })
                  }
                />
              </label>
              <label>
                <span>Building width (m)</span>
                <input
                  type="number"
                  min="1.5"
                  max="300"
                  step="0.1"
                  value={scaleOptions.buildingWidthM ?? ""}
                  placeholder="Auto"
                  onChange={(event) =>
                    setScale({
                      buildingWidthM: event.target.value
                        ? Number(event.target.value)
                        : undefined,
                    })
                  }
                />
              </label>
              <label>
                <span>Wall height (m)</span>
                <input
                  type="number"
                  min="1.5"
                  max="10"
                  step="0.1"
                  value={scaleOptions.wallHeightM ?? ""}
                  placeholder={model ? "2.8" : "Auto"}
                  onChange={(event) =>
                    setScale({
                      wallHeightM: event.target.value
                        ? Number(event.target.value)
                        : undefined,
                    })
                  }
                />
              </label>
            </div>
            <p className="architecture-note">
              Scale source: {model?.scale.source ?? "—"}
              {model?.scale.note ? ` · ${model.scale.note}` : ""}
            </p>

            <div className="correction-list">
              <h4>Rooms</h4>
              {model?.rooms.length ? (
                model.rooms.map((room) => {
                  const correction = roomCorrection(room.id);
                  return (
                    <div className="correction-row" key={room.id}>
                      <span className="room-area">{room.area.toFixed(1)} m²</span>
                      <input
                        aria-label={`Name for ${room.name}`}
                        value={correction?.name ?? room.name}
                        onChange={(event) =>
                          setRoomCorrection(room.id, { name: event.target.value })
                        }
                      />
                      <select
                        aria-label={`Type for ${room.name}`}
                        value={correction?.type ?? room.type}
                        onChange={(event) =>
                          setRoomCorrection(room.id, {
                            type: event.target.value as RoomType,
                          })
                        }
                      >
                        {ROOM_TYPES.map((type) => (
                          <option key={type} value={type}>{type}</option>
                        ))}
                      </select>
                    </div>
                  );
                })
              ) : (
                <p className="architecture-empty">No rooms detected yet.</p>
              )}
            </div>

            <div className="correction-list">
              <h4>Openings ({openingRows.length})</h4>
              {openingRows.length ? (
                openingRows.map((opening) => {
                  const correction = openingCorrection(opening.id);
                  const decision = correction?.decision ?? "accept";
                  return (
                    <div className="correction-row" key={opening.id}>
                      <span className="opening-id" title={opening.reason}>
                        {opening.id}
                      </span>
                      <select
                        aria-label={`Classification for ${opening.id}`}
                        value={correction?.kind ?? opening.kind}
                        onChange={(event) =>
                          setOpeningCorrection(
                            opening.id,
                            decision,
                            event.target.value as "door" | "window",
                          )
                        }
                      >
                        <option value="door">Door</option>
                        <option value="window">Window</option>
                      </select>
                      <button
                        type="button"
                        className={decision === "accept" ? "is-active" : ""}
                        onClick={() =>
                          setOpeningCorrection(
                            opening.id,
                            "accept",
                            correction?.kind ?? opening.kind,
                          )
                        }
                      >
                        Keep
                      </button>
                      <button
                        type="button"
                        className={decision === "reject" ? "is-active" : ""}
                        onClick={() =>
                          setOpeningCorrection(
                            opening.id,
                            "reject",
                            correction?.kind ?? opening.kind,
                          )
                        }
                      >
                        Remove
                      </button>
                    </div>
                  );
                })
              ) : (
                <p className="architecture-empty">No openings detected.</p>
              )}
            </div>

            <button
              type="button"
              className="apply-corrections"
              disabled={!model || isProcessing || (!hasCorrections && !hasScale)}
              onClick={onRegenerate}
            >
              Apply &amp; regenerate
            </button>
          </div>
        </div>
      )}

      {openSection === "checks" && (
        <div className="architecture-body check-grid">
          <div>
            <h4>Geometry validation</h4>
            <p className={`validation-summary ${statusClass(model?.validation.status ?? "")}`}>
              {model?.validation.status ?? "No model yet"}
            </p>
            {model?.validation.checks.map((check) => (
              <div className="check-row" key={check.id}>
                <span className={`status ${statusClass(check.status)}`}>{check.status}</span>
                <span className="check-label">{check.label}</span>
                <span className="check-detail">{check.detail}</span>
              </div>
            ))}
            {model?.validation.warnings.map((warning) => (
              <p className="check-warning" key={warning}>
                <AlertTriangle size={12} /> {warning}
              </p>
            ))}
          </div>
          <div>
            <h4>Preliminary building rules</h4>
            <p className="architecture-note">{model?.compliance.note ?? "No model yet"}</p>
            {model?.compliance.results.map((result) => (
              <div className="check-row" key={result.id}>
                <span className={`status ${statusClass(result.status)}`}>{result.status}</span>
                <span className="check-label">{result.label}</span>
                <span className="check-detail">{result.detail}</span>
              </div>
            ))}
          </div>
        </div>
      )}

      {openSection === "debug" && (
        <div className="architecture-body debug-grid">
          {model?.debugArtifacts.length ? (
            model.debugArtifacts.map((artifact) => (
              <a key={artifact.key} href={artifact.path} target="_blank" rel="noreferrer">
                <img src={artifact.path} alt={artifact.label} />
                <span>{artifact.label}</span>
              </a>
            ))
          ) : (
            <p className="architecture-empty">No debug artifacts were produced.</p>
          )}
          {model?.stages.length ? (
            <table className="stage-table">
              <thead><tr><th>Stage</th><th>ms</th><th>Kept</th><th>Rejected</th></tr></thead>
              <tbody>
                {model.stages.map((stage, index) => (
                  <tr key={`${stage.stage}-${index}`}>
                    <td>{stage.stage}</td>
                    <td>{stage.elapsedMs}</td>
                    <td>{stage.produced}</td>
                    <td>{stage.rejected}</td>
                  </tr>
                ))}
              </tbody>
            </table>
          ) : null}
        </div>
      )}
    </section>
  );
}

export default ArchitectureTools;
