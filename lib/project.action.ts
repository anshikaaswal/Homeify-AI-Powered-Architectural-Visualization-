const STORAGE_KEY = "homeify.projects.v1";

const readProjects = (): DesignItem[] => {
  if (typeof window === "undefined") return [];
  try {
    const raw = window.localStorage.getItem(STORAGE_KEY);
    const parsed: unknown = raw ? JSON.parse(raw) : [];
    return Array.isArray(parsed) ? (parsed as DesignItem[]) : [];
  } catch (error) {
    console.error("Could not read local Homeify projects:", error);
    return [];
  }
};

const writeProjects = (projects: DesignItem[]) => {
  if (typeof window === "undefined") return false;
  try {
    window.localStorage.setItem(STORAGE_KEY, JSON.stringify(projects));
    return true;
  } catch (error) {
    console.error("Could not save Homeify projects locally:", error);
    return false;
  }
};

// Temporary local-only project storage. A server database can replace this later.
export const createProject = async ({ item }: CreateProjectParams): Promise<DesignItem | null> => {
  const projects = readProjects();
  const next = { ...item, ownerId: item.ownerId ?? "local-user" };
  const updated = [next, ...projects.filter((project) => project.id !== next.id)];
  return writeProjects(updated) ? next : null;
};

export const getProjects = async (): Promise<DesignItem[]> => readProjects();

export const getProjectById = async ({ id }: { id: string }): Promise<DesignItem | null> =>
  readProjects().find((project) => project.id === id) ?? null;

export const deleteProject = async ({ id }: { id: string }): Promise<boolean> => {
  const projects = readProjects();
  const project = projects.find((item) => item.id === id);
  const saved = writeProjects(projects.filter((item) => item.id !== id));

  if (!saved || !project || typeof window === "undefined") return saved;

  const jobId =
    project.generationId ||
    project.modelUrl?.match(/\/api\/models\/([A-Za-z0-9_-]+)\./)?.[1] ||
    project.architectureUrl?.match(/\/api\/models\/([A-Za-z0-9_-]+)\./)?.[1];

  if (jobId) {
    void fetch(`/api/projects/${encodeURIComponent(jobId)}`, {
      method: "DELETE",
      keepalive: true,
    }).catch(() => {
      // Server artifacts are cached only; the local project is already deleted.
    });
  }

  return saved;
};
