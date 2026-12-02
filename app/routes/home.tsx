import type { Route } from "./+types/home";
import Navbar from "../../components/Navbar";
import {ArrowRight, ArrowUpRight, Clock, Layers, Trash2} from "lucide-react";
import Button from "../../components/ui/Button";
import DeleteProjectDialog from "../../components/DeleteProjectDialog";
import Upload from "../../components/upload";
import {useNavigate} from "react-router";
import {useEffect, useRef, useState} from "react";
import {createProject, deleteProject, getProjects} from "../../lib/project.action";

export function meta({}: Route.MetaArgs) {
  return [
    { title: "Homeify | Architectural Visualization" },
    { name: "description", content: "Generate and validate architectural floor plans with Homeify." },
  ];
}

export default function Home() {
    const navigate = useNavigate();
    const [projects, setProjects] = useState<DesignItem[]>([]);
    const [projectToDelete, setProjectToDelete] = useState<DesignItem | null>(null);
    const [isDeleting, setIsDeleting] = useState(false);
    const [deleteError, setDeleteError] = useState("");
    const isCreatingProjectRef = useRef(false);

    const handleUploadComplete = async (base64Image: string) => {
        try {

            if(isCreatingProjectRef.current) return false;
            isCreatingProjectRef.current = true;
            const newId = Date.now().toString();
            const name = `Residence ${newId}`;

            const newItem = {
                id: newId, name, sourceImage: base64Image,
                renderedImage: undefined,
                timestamp: Date.now()
            }

            const saved = await createProject({ item: newItem, visibility: 'private' });

            if(!saved) {
                console.error("Failed to create project");
                return false;
            }

            setProjects((prev) => [saved, ...prev]);

            navigate(`/visualizer/${newId}`, {
                state: {
                    initialImage: saved.sourceImage,
                    initialRendered: saved.renderedImage || null,
                    name
                }
            });

            return true;
        } finally {
            isCreatingProjectRef.current = false;
        }
    }

    useEffect(() => {
        const fetchProjects = async () => {
            const items = await getProjects();

            setProjects(items)
        }

        fetchProjects();
    }, []);

    const closeDeleteDialog = () => {
        if (isDeleting) return;
        setProjectToDelete(null);
        setDeleteError("");
    };

    const handleDeleteProject = async () => {
        if (!projectToDelete || isDeleting) return;
        setIsDeleting(true);
        setDeleteError("");

        try {
            const deleted = await deleteProject({ id: projectToDelete.id });
            if (!deleted) throw new Error("Could not write local projects.");
            setProjects((prev) => prev.filter((item) => item.id !== projectToDelete.id));
            setProjectToDelete(null);
        } catch (error) {
            console.error("Failed to delete project:", error);
            setDeleteError("We couldn't delete this project. Please try again.");
        } finally {
            setIsDeleting(false);
        }
    };

  return (
      <div className="home">
          <Navbar />

          <section className="hero">
              <div className="announce">
                  <div className="dot">
                      <div className="pulse"></div>
                  </div>

                  <p>Introducing Homeify</p>
              </div>

              <h1>Design smarter homes with Homeify</h1>

              <p className="subtitle">
                  Homeify helps you work with floor plans, create architectural visualizations, and validate building requirements.
              </p>

              <div className="actions">
                  <a href="#upload" className="cta">
                      Start Building <ArrowRight className="icon" />
                  </a>

                  <Button variant="outline" size="lg" className="demo">
                      Watch Demo
                  </Button>
              </div>

              <div id="upload" className="upload-shell">
                <div className="grid-overlay" />

                  <div className="upload-card">
                      <div className="upload-head">
                          <div className="upload-icon">
                              <Layers className="icon" />
                          </div>

                          <h3>Upload your floor plan</h3>
                          <p>Supports JPG, PNG, formats up to 10MB</p>
                      </div>

                      <Upload onComplete={handleUploadComplete} />
                  </div>
              </div>
          </section>

          <section className="projects" id="projects">
              <div className="section-inner">
                  <div className="section-head">
                      <div className="copy">
                          <h2>Projects</h2>
                          <p>Your recent projects saved in this browser.</p>
                      </div>
                  </div>

                  <div className="projects-grid">
                      {projects.length === 0 && (
                          <div className="empty">No projects yet. Upload a floor plan to create one.</div>
                      )}

                      {projects.map((project) => {
                          const {id, name, renderedImage, sourceImage, timestamp} = project;

                          return (
                              <div key={id} className="project-card group" onClick={() => navigate(`/visualizer/${id}`)}>
                                  <div className="preview">
                                      <img src={renderedImage || sourceImage} alt="Project" />

                                      <div className="badge">
                                          <span>Local project</span>
                                      </div>

                                      <button
                                          type="button"
                                          className="delete-project"
                                          aria-label={`Delete ${name || "project"}`}
                                          title="Delete project"
                                          onClick={(event) => {
                                              event.stopPropagation();
                                              setDeleteError("");
                                              setProjectToDelete(project);
                                          }}
                                      >
                                          <Trash2 size={15} />
                                      </button>
                                  </div>

                                  <div className="card-body">
                                      <div>
                                          <h3>{name}</h3>

                                          <div className="meta">
                                              <Clock size={12} />
                                              <span>{new Date(timestamp).toLocaleDateString()}</span>
                                              <span>Homeify
                                              </span>
                                          </div>
                                      </div>
                                      <div className="arrow">
                                          <ArrowUpRight size={18} />
                                      </div>
                                  </div>
                              </div>
                          );
                      })}
                  </div>
              </div>
          </section>

          {projectToDelete && (
              <DeleteProjectDialog
                  projectName={projectToDelete.name}
                  isDeleting={isDeleting}
                  error={deleteError}
                  onConfirm={() => void handleDeleteProject()}
                  onCancel={closeDeleteDialog}
              />
          )}
      </div>
  )
}