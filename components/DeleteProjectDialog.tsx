import { AlertCircle, Trash2 } from "lucide-react";
import Button from "./ui/Button";

type DeleteProjectDialogProps = {
  projectName?: string | null;
  isDeleting?: boolean;
  error?: string;
  onConfirm: () => void;
  onCancel: () => void;
};

export default function DeleteProjectDialog({
  projectName,
  isDeleting = false,
  error = "",
  onConfirm,
  onCancel,
}: DeleteProjectDialogProps) {
  return (
    <div
      className="delete-modal"
      role="dialog"
      aria-modal="true"
      aria-labelledby="delete-project-title"
    >
      <div className="panel">
        <div className="icon">
          <Trash2 className="alert" size={22} />
        </div>

        <h3 id="delete-project-title">Delete this project?</h3>
        <p>
          <strong>{projectName || "This project"}</strong> will be removed from
          this browser. The generated 3D model cannot be recovered afterwards.
        </p>

        {error && (
          <p className="delete-error" role="alert">
            <AlertCircle size={14} />
            {error}
          </p>
        )}

        <div className="actions">
          <Button
            variant="primary"
            className="confirm"
            onClick={onConfirm}
            disabled={isDeleting}
          >
            {isDeleting ? "Deleting..." : "Delete project"}
          </Button>
          <Button
            variant="ghost"
            className="cancel"
            onClick={onCancel}
            disabled={isDeleting}
          >
            Cancel
          </Button>
        </div>
      </div>
    </div>
  );
}
