import { useState, type ChangeEvent, type ReactNode, type Ref } from "react";
import { Eye, EyeOff, Lock } from "lucide-react";

type BaseFieldProps = {
  id: string;
  label: string;
  value: string;
  onChange: (event: ChangeEvent<HTMLInputElement>) => void;
  error?: string;
  placeholder?: string;
  autoComplete?: string;
  inputRef?: Ref<HTMLInputElement>;
  disabled?: boolean;
  icon?: ReactNode;
};

type TextFieldProps = BaseFieldProps & {
  type?: "text" | "email";
  inputMode?: "text" | "email";
  maxLength?: number;
};

export const TextField = ({
  id,
  label,
  value,
  onChange,
  error,
  placeholder,
  autoComplete,
  inputRef,
  disabled,
  icon,
  type = "text",
  inputMode,
  maxLength,
}: TextFieldProps) => (
  <div className="field">
    <label className="field-label" htmlFor={id}>
      {label}
    </label>
    <div className={`field-control${error ? " has-error" : ""}`}>
      {icon ? <span className="field-icon">{icon}</span> : null}
      <input
        id={id}
        ref={inputRef}
        type={type}
        inputMode={inputMode}
        maxLength={maxLength}
        value={value}
        onChange={onChange}
        placeholder={placeholder}
        autoComplete={autoComplete}
        disabled={disabled}
        aria-invalid={Boolean(error)}
        aria-describedby={error ? `${id}-error` : undefined}
      />
    </div>
    {error ? (
      <p className="field-error" id={`${id}-error`} role="alert">
        {error}
      </p>
    ) : null}
  </div>
);

export const PasswordField = ({
  id,
  label,
  value,
  onChange,
  error,
  placeholder = "Enter your password",
  autoComplete = "current-password",
  inputRef,
  disabled,
}: BaseFieldProps) => {
  const [visible, setVisible] = useState(false);

  return (
    <div className="field">
      <label className="field-label" htmlFor={id}>
        {label}
      </label>
      <div className={`field-control${error ? " has-error" : ""}`}>
        <span className="field-icon">
          <Lock size={17} aria-hidden="true" />
        </span>
        <input
          id={id}
          ref={inputRef}
          type={visible ? "text" : "password"}
          value={value}
          onChange={onChange}
          placeholder={placeholder}
          autoComplete={autoComplete}
          disabled={disabled}
          aria-invalid={Boolean(error)}
          aria-describedby={error ? `${id}-error` : undefined}
        />
        <button
          className="password-toggle"
          type="button"
          onClick={() => setVisible((current) => !current)}
          aria-label={visible ? "Hide password" : "Show password"}
          aria-pressed={visible}
        >
          {visible ? <EyeOff size={18} /> : <Eye size={18} />}
        </button>
      </div>
      {error ? (
        <p className="field-error" id={`${id}-error`} role="alert">
          {error}
        </p>
      ) : null}
    </div>
  );
};
