import { useNavigate, useParams } from "react-router";
import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type ComponentType,
  type FormEvent,
} from "react";
import {
  generate3DView,
  getArchitectureModel,
  getGenerationConfig,
  type GenerationJob,
} from "../../lib/ai.action";
import ArchitectureTools from "../../components/ArchitectureTools";
import type {
  ArchitectureCorrections,
  ArchitectureModel,
  ManualScaleOptions,
} from "../../lib/architecture";
import {
  AlertCircle,
  Box,
  Download,
  RefreshCcw,
  Share2,
  Trash2,
  X,
} from "lucide-react";
import Button from "../../components/ui/Button";
import DeleteProjectDialog from "../../components/DeleteProjectDialog";
import {
  createProject,
  deleteProject,
  getProjectById,
} from "../../lib/project.action";
import {
  ReactCompareSlider,
  ReactCompareSliderImage,
} from "react-compare-slider";

type ModelViewerProps = {
  modelUrl: string;
  onSnapshot?: (dataUrl: string) => void;
  onError?: (message: string) => void;
};

type ArchitecturalViewerProps = {
  model: ArchitectureModel;
  onSnapshot?: (dataUrl: string) => void;
  onError?: (message: string) => void;
};

const VisualizerId = () => {
  const { id } = useParams();
  const navigate = useNavigate();
  const userId = "local-user";
  const userName = "Local User";

  const [project, setProject] = useState<DesignItem | null>(null);
  const [isProjectLoading, setIsProjectLoading] = useState(true);
  const [isProcessing, setIsProcessing] = useState(false);
  const [currentImage, setCurrentImage] = useState<string | null>(null);
  const [modelUrl, setModelUrl] = useState<string | null>(null);
  const [architectureUrl, setArchitectureUrl] = useState<string | null>(null);
  const [architectureModel, setArchitectureModel] =
    useState<ArchitectureModel | null>(null);
  const [scaleOptions, setScaleOptions] = useState<ManualScaleOptions>({});
  const [corrections, setCorrections] = useState<ArchitectureCorrections>({});
  const [prompt, setPrompt] = useState("");
  const [generationProgress, setGenerationProgress] = useState(0);
  const [generationStatus, setGenerationStatus] = useState("");
  const [generationError, setGenerationError] = useState("");
  const [generationConfigured, setGenerationConfigured] = useState<
    boolean | null
  >(null);
  const [generationProvider, setGenerationProvider] = useState<string | null>(
    null,
  );
  const [generationConfigReason, setGenerationConfigReason] = useState("");
  const [isSharing, setIsSharing] = useState(false);
  const [shareMessage, setShareMessage] = useState("");
  const [isDeleteOpen, setIsDeleteOpen] = useState(false);
  const [isDeleting, setIsDeleting] = useState(false);
  const [deleteError, setDeleteError] = useState("");
  const [Viewer, setViewer] = useState<ComponentType<ModelViewerProps> | null>(
    null,
  );
  const [ArchitecturalViewer, setArchitecturalViewer] =
    useState<ComponentType<ArchitecturalViewerProps> | null>(null);

  const isMountedRef = useRef(true);
  const projectRef = useRef<DesignItem | null>(null);
  const savedSnapshotRef = useRef<string | null>(null);
  const generationControllerRef = useRef<AbortController | null>(null);

  useEffect(() => {
    isMountedRef.current = true;

    return () => {
      isMountedRef.current = false;
      generationControllerRef.current?.abort();
    };
  }, []);

  useEffect(() => {
    projectRef.current = project;
  }, [project]);

  // Three.js and React Three Fiber are browser-only. Load the viewer lazily so
  // server rendering stays untouched and the initial page bundle stays lean.
  useEffect(() => {
    let active = true;

    import("../../components/three/ModelViewer")
      .then((module) => {
        if (active) setViewer(() => module.default);
      })
      .catch((error) => {
        console.error("Could not load the 3D viewer:", error);
        if (active) {
          setGenerationError(
            "The 3D viewer could not be loaded. Refresh the page and try again.",
          );
        }
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    let active = true;

    import("../../components/three/ArchitecturalViewer")
      .then((module) => {
        if (active) setArchitecturalViewer(() => module.default);
      })
      .catch((error) => {
        console.error("Could not load the architectural viewer:", error);
      });

    return () => {
      active = false;
    };
  }, []);

  useEffect(() => {
    const controller = new AbortController();

    getGenerationConfig(controller.signal)
      .then((config) => {
        if (!controller.signal.aborted) {
          setGenerationConfigured(config.configured);
          setGenerationProvider(config.provider);
          setGenerationConfigReason(config.reason || "");
        }
      })
      .catch(() => {
        if (!controller.signal.aborted) setGenerationConfigured(false);
      });

    return () => controller.abort();
  }, []);

  const handleBack = () => navigate("/");

  const handleDeleteProject = async () => {
    if (!id || !project || isDeleting || isProcessing) return;

    setIsDeleting(true);
    setDeleteError("");

    try {
      const deleted = await deleteProject({ id });
      if (!deleted) throw new Error("Could not write local projects.");
      navigate("/");
    } catch (error) {
      console.error("Failed to delete project:", error);
      if (isMountedRef.current) {
        setDeleteError("We couldn't delete this project. Please try again.");
      }
    } finally {
      if (isMountedRef.current) setIsDeleting(false);
    }
  };

  const handleShare = async () => {
    if (!project || !currentImage || isSharing) return;

    setIsSharing(true);
    setShareMessage("");

    try {
      const sharedProject = project.isPublic
        ? project
        : await createProject({
            item: {
              ...project,
              renderedImage: currentImage,
              ownerId: project.ownerId ?? userId ?? null,
              sharedBy: project.sharedBy ?? userName ?? null,
              sharedAt: new Date().toISOString(),
              isPublic: true,
            },
            visibility: "public",
          });

      if (!sharedProject) {
        throw new Error("The project could not be published.");
      }

      setProject(sharedProject);
      projectRef.current = sharedProject;
      const shareUrl = new URL(
        `/visualizer/${encodeURIComponent(sharedProject.id)}`,
        window.location.origin,
      ).toString();

      if (navigator.share) {
        await navigator.share({
          title: sharedProject.name || "Homeify design",
          text: "View my Homeify design",
          url: shareUrl,
        });
        setShareMessage("Project shared.");
      } else {
        await navigator.clipboard.writeText(shareUrl);
        setShareMessage("Public link copied to clipboard.");
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") {
        setShareMessage(
          "Sharing cancelled. The project is public and can be shared later.",
        );
      } else {
        console.error("Failed to share project:", error);
        setShareMessage(
          error instanceof Error
            ? error.message
            : "Unable to share this project. Please try again.",
        );
      }
    } finally {
      setIsSharing(false);
    }
  };

  const handleExport = async () => {
    if (!currentImage) return;

    const extension =
      currentImage.startsWith("data:image/jpeg") ||
      /\.(?:jpe?g)(?:\?|$)/i.test(currentImage)
        ? "jpg"
        : "png";
    const fileName = `homeify-${id || "design"}.${extension}`;

    try {
      const response = await fetch(currentImage);
      if (!response.ok) throw new Error("Could not read the render.");
      const blob = await response.blob();
      const objectUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objectUrl;
      link.download = fileName;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
      window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
    } catch (error) {
      console.error("Could not export the render:", error);
      const link = document.createElement("a");
      link.href = currentImage;
      link.download = fileName;
      document.body.appendChild(link);
      link.click();
      document.body.removeChild(link);
    }
  };

  const handleGenerate = async (event?: FormEvent<HTMLFormElement>) => {
    event?.preventDefault();

    if (!project || isProcessing) return;

    const trimmedPrompt = prompt.trim();

    if (!trimmedPrompt && !project.sourceImage) {
      setGenerationError(
        "Describe the room or design you want to create before generating.",
      );
      return;
    }

    if (generationConfigured === false) {
      setGenerationError(
        generationConfigReason ||
          "3D generation is not configured yet. Run `npm run setup:3d` or add MESHY_API_KEY to your .env file and restart the app.",
      );
      return;
    }

    const controller = new AbortController();
    generationControllerRef.current = controller;

    setGenerationError("");
    setShareMessage("");
    setIsProcessing(true);
    setGenerationProgress(2);
    setGenerationStatus("Preparing your 3D generation");

    try {
      const result = await generate3DView({
        prompt: trimmedPrompt,
        sourceImage: trimmedPrompt ? null : project.sourceImage,
        projectId: id,
        scaleOptions: trimmedPrompt ? undefined : scaleOptions,
        corrections: trimmedPrompt ? undefined : corrections,
        signal: controller.signal,
        onProgress: (job: GenerationJob) => {
          if (!isMountedRef.current) return;
          setGenerationProgress(job.progress);
          setGenerationStatus(job.message);
        },
      });

      if (!isMountedRef.current) return;

      setModelUrl(result.modelUrl ?? null);
      setArchitectureUrl(result.architectureUrl ?? null);
      setArchitectureModel(null);
      setGenerationProgress(100);
      setGenerationStatus("Your 3D design is ready");

      if (result.architectureUrl) {
        getArchitectureModel(result.architectureUrl)
          .then((model) => {
            if (isMountedRef.current) setArchitectureModel(model);
          })
          .catch((error) => {
            console.error("Could not load the structured architecture:", error);
          });
      }

      const coverImage =
        result.previewImageUrl || result.thumbnailUrl || null;
      if (coverImage) setCurrentImage(coverImage);

      const updatedItem: DesignItem = {
        ...project,
        renderedImage: coverImage || project.renderedImage || null,
        modelUrl: result.modelUrl ?? null,
        architectureUrl: result.architectureUrl ?? null,
        architectureValidation: result.architectureValidation ?? null,
        scaleOptions: trimmedPrompt ? null : scaleOptions,
        corrections: trimmedPrompt ? null : corrections,
        generationId: result.jobId,
        prompt: result.prompt || trimmedPrompt || null,
        provider: result.provider,
        timestamp: Date.now(),
        ownerId: project.ownerId ?? userId ?? null,
        isPublic: project.isPublic ?? false,
      };

      const saved = await createProject({
        item: updatedItem,
        visibility: "private",
      });

      if (!isMountedRef.current) return;

      const nextProject = saved ?? updatedItem;
      setProject(nextProject);
      projectRef.current = nextProject;
      savedSnapshotRef.current = nextProject.renderedImage ?? null;

      if (nextProject.renderedImage) {
        setCurrentImage(nextProject.renderedImage);
      }
      if (nextProject.prompt) {
        setPrompt(nextProject.prompt);
      }
    } catch (error) {
      if (error instanceof DOMException && error.name === "AbortError") return;

      console.error("Generation failed:", error);
      if (isMountedRef.current) {
        setGenerationError(
          error instanceof Error
            ? error.message
            : "The 3D design could not be generated. Please try again.",
        );
      }
    } finally {
      if (generationControllerRef.current === controller) {
        generationControllerRef.current = null;
      }
      if (isMountedRef.current) setIsProcessing(false);
    }
  };

  const handleExportArchitecture = () => {
    if (!architectureModel) return;
    const blob = new Blob([JSON.stringify(architectureModel, null, 2)], {
      type: "application/json",
    });
    const objectUrl = URL.createObjectURL(blob);
    const link = document.createElement("a");
    link.href = objectUrl;
    link.download = `homeify-architecture-${id || "design"}.json`;
    document.body.appendChild(link);
    link.click();
    document.body.removeChild(link);
    window.setTimeout(() => URL.revokeObjectURL(objectUrl), 1000);
  };

  const handleSnapshot = useCallback((dataUrl: string) => {
    setCurrentImage(dataUrl);

    const current = projectRef.current;
    if (!current || savedSnapshotRef.current === dataUrl) return;

    savedSnapshotRef.current = dataUrl;
    const updatedItem: DesignItem = {
      ...current,
      renderedImage: dataUrl,
      timestamp: Date.now(),
    };

    projectRef.current = updatedItem;
    setProject(updatedItem);
    void createProject({ item: updatedItem, visibility: "private" });
  }, []);

  useEffect(() => {
    let isMounted = true;

    const loadProject = async () => {
      if (!id) {
        setIsProjectLoading(false);
        return;
      }

      setIsProjectLoading(true);

      const fetchedProject = await getProjectById({ id });

      if (!isMounted) return;

      setProject(fetchedProject);
      projectRef.current = fetchedProject;
      setCurrentImage(fetchedProject?.renderedImage || null);
      setModelUrl(fetchedProject?.modelUrl || null);
      setArchitectureUrl(fetchedProject?.architectureUrl || null);
      setArchitectureModel(null);
      setScaleOptions(fetchedProject?.scaleOptions ?? {});
      setCorrections(fetchedProject?.corrections ?? {});
      setPrompt(fetchedProject?.prompt || "");
      savedSnapshotRef.current = fetchedProject?.renderedImage || null;
      setIsProjectLoading(false);

      if (fetchedProject?.architectureUrl) {
        getArchitectureModel(fetchedProject.architectureUrl)
          .then((model) => {
            if (isMounted) setArchitectureModel(model);
          })
          .catch((error) => {
            console.error("Could not load the structured architecture:", error);
          });
      }
    };

    loadProject();

    return () => {
      isMounted = false;
    };
  }, [id]);

  return (
    <div className="visualizer">
      <nav className="topbar">
        <div className="brand">
          <Box className="logo" />

          <span className="name">Homeify</span>
        </div>
        <Button variant="ghost" size="sm" onClick={handleBack} className="exit">
          <X className="icon" /> Exit Editor
        </Button>
      </nav>

      <section className="content">
        <div className="panel">
          <div className="panel-header">
            <div className="panel-meta">
              <p>Project</p>
              <h2>{project?.name || `Residence ${id}`}</h2>
              <p className="note">Created by You</p>
            </div>

            <div className="panel-actions">
              <Button
                size="sm"
                variant="outline"
                onClick={handleExportArchitecture}
                className="export"
                disabled={!architectureModel}
              >
                <Download className="w-4 h-4 mr-2" /> JSON
              </Button>
              <Button
                size="sm"
                onClick={() => void handleExport()}
                className="export"
                disabled={!currentImage}
              >
                <Download className="w-4 h-4 mr-2" /> Export
              </Button>
              <Button
                size="sm"
                onClick={handleShare}
                className="share"
                disabled={!project || !currentImage || isSharing || isProcessing}
              >
                <Share2 className="w-4 h-4 mr-2" />
                {isSharing ? "Sharing..." : "Share"}
              </Button>
              <Button
                size="sm"
                variant="outline"
                onClick={() => {
                  setDeleteError("");
                  setIsDeleteOpen(true);
                }}
                className="delete-project-button"
                disabled={!project || isProcessing || isDeleting}
              >
                <Trash2 className="w-4 h-4 mr-2" /> Delete
              </Button>
            </div>
            {shareMessage && (
              <p className="note" role="status">
                {shareMessage}
              </p>
            )}
          </div>

          <form className="prompt-bar" onSubmit={handleGenerate}>
            <div className="prompt-field">
              <label htmlFor="design-prompt">Design prompt</label>
              <textarea
                id="design-prompt"
                rows={2}
                maxLength={800}
                value={prompt}
                onChange={(event) => setPrompt(event.target.value)}
                placeholder="A sunlit Scandinavian living room with oak floors, a linen sofa, and floor-to-ceiling windows..."
                disabled={isProjectLoading}
              />
              <p className="prompt-help">
                {project?.sourceImage
                  ? "Leave the prompt empty to rebuild the uploaded floor plan with the local deterministic engine."
                  : generationProvider === "floorplan3d"
                    ? "The local OpenCV engine rebuilds uploaded floor plans. Upload a plan, or add a Meshy key to generate from text."
                    : "Describe the room, interior, or building you want to create."}
              </p>
            </div>
            <Button
              type="submit"
              size="sm"
              className="generate"
              disabled={isProcessing || isProjectLoading || !project}
            >
              {isProcessing
                ? "Generating..."
                : modelUrl
                  ? "Regenerate"
                  : "Generate 3D"}
            </Button>
          </form>

          {generationConfigured === false && !generationError && (
            <div className="generation-config" role="status">
              <span>
                {generationConfigReason ? (
                  generationConfigReason
                ) : (
                  <>
                    3D generation is not set up yet. Run{" "}
                    <code>npm run setup:3d</code> or add{" "}
                    <code>MESHY_API_KEY</code> to <code>.env</code>, then
                    restart the app.
                  </>
                )}
              </span>
            </div>
          )}

          {generationError && (
            <div className="generation-error" role="alert">
              <AlertCircle size={14} />
              <p>{generationError}</p>
              <button
                type="button"
                onClick={() => setGenerationError("")}
                aria-label="Dismiss error"
              >
                <X size={14} />
              </button>
            </div>
          )}

          {project?.sourceImage && (
            <ArchitectureTools
              model={architectureModel}
              sourceImage={project?.sourceImage}
              scaleOptions={scaleOptions}
              corrections={corrections}
              isProcessing={isProcessing}
              onScaleChange={setScaleOptions}
              onCorrectionsChange={setCorrections}
              onRegenerate={() => void handleGenerate()}
            />
          )}

          <div
            className={`render-area ${
              modelUrl || architectureUrl ? "viewer-area" : ""
            } ${isProcessing ? "is-processing" : ""}`}
          >
            {architectureModel ? (
              ArchitecturalViewer ? (
                <ArchitecturalViewer
                  key={architectureUrl ?? "architecture"}
                  model={architectureModel}
                  onSnapshot={handleSnapshot}
                  onError={(message) =>
                    console.error("Architectural viewer error:", message)
                  }
                />
              ) : (
                <div className="render-placeholder">
                  <div className="viewer-loading" role="status">
                    <RefreshCcw className="spinner" />
                    <span>Loading architectural viewer…</span>
                  </div>
                </div>
              )
            ) : modelUrl ? (
              Viewer ? (
                <Viewer
                  key={modelUrl}
                  modelUrl={modelUrl}
                  onSnapshot={handleSnapshot}
                  onError={(message) =>
                    console.error("3D viewer error:", message)
                  }
                />
              ) : (
                <div className="render-placeholder">
                  <div className="viewer-loading" role="status">
                    <RefreshCcw className="spinner" />
                    <span>Loading 3D viewer…</span>
                  </div>
                </div>
              )
            ) : currentImage ? (
              <img
                src={currentImage}
                alt="Homeify architectural render"
                className="render-img"
              />
            ) : (
              <div className="render-placeholder">
                {project?.sourceImage && (
                  <img
                    src={project.sourceImage}
                    alt="Original floor plan"
                    className="render-fallback"
                  />
                )}
                <div className="viewer-empty">
                  <Box className="icon" />
                  <p>Describe your space to generate an explorable 3D model.</p>
                  <span>
                    Drag to orbit, scroll to zoom, and inspect every angle.
                  </span>
                </div>
              </div>
            )}

            {isProcessing && (
              <div className="render-overlay">
                <div className="rendering-card">
                  <RefreshCcw className="spinner" />
                  <span className="title">Generating 3D design</span>
                  <span className="subtitle">
                    {generationStatus || "Working with the AI model"}
                  </span>
                  <div className="bar">
                    <div
                      className="fill"
                      style={{
                        width: `${Math.max(4, generationProgress)}%`,
                      }}
                    />
                  </div>
                  <span className="percent">
                    {Math.round(generationProgress)}%
                  </span>
                </div>
              </div>
            )}
          </div>
        </div>

        <div className="panel compare">
          <div className="panel-header">
            <div className="panel-meta">
              <p>Comparison</p>
              <h3>Before and After</h3>
            </div>
            <div className="hint">Drag to compare</div>
          </div>

          <div className="compare-stage">
            {project?.sourceImage && currentImage ? (
              <ReactCompareSlider
                defaultValue={50}
                style={{ width: "100%", height: "auto" }}
                itemOne={
                  <ReactCompareSliderImage
                    src={project.sourceImage}
                    alt="before"
                    className="compare-img"
                  />
                }
                itemTwo={
                  <ReactCompareSliderImage
                    src={currentImage}
                    alt="after"
                    className="compare-img"
                  />
                }
              />
            ) : (
              <div className="compare-fallback">
                {project?.sourceImage && (
                  <img
                    src={project.sourceImage}
                    alt="Before"
                    className="compare-img"
                  />
                )}
              </div>
            )}
          </div>
        </div>
      </section>

      {isDeleteOpen && (
        <DeleteProjectDialog
          projectName={project?.name}
          isDeleting={isDeleting || isProcessing}
          error={deleteError}
          onConfirm={() => void handleDeleteProject()}
          onCancel={() => {
            if (isDeleting || isProcessing) return;
            setIsDeleteOpen(false);
            setDeleteError("");
          }}
        />
      )}
    </div>
  );
};

export default VisualizerId;
