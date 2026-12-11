;;; gneiss-repl.el --- Interactive Gneiss development -*- lexical-binding: t; -*-
;; Package-Requires: ((emacs "28.1"))
;;; Commentary:
;; Direct Stage 5–6 protocol client.  One project session is active at a time.
;; C-c C-p is a repair prefix; C-c C-p C-p displays the candidate.
;;; Code:
(require 'cl-lib)
(require 'comint)
(require 'eldoc)
(require 'xref)
(require 'subr-x)
(require 'thingatpt)
(require 'pulse)
(require 'gneiss-mode)

(defcustom gneiss-repl-request-timeout 10
  "Maximum seconds to wait for a synchronous server response."
  :type 'number :group 'gneiss)
(defcustom gneiss-repl-eval-timeout nil
  "Seconds to wait for an interactive `eval' response, or nil for no timeout."
  :type '(choice (const :tag "No timeout" nil) number) :group 'gneiss)
(cl-defstruct (gneiss-repl--session (:constructor gneiss-repl--make-session))
  process root (module "user") (generation 0) candidate base-gen shelved-candidates conditions repair-index
  module-list module-list-generation repair-sources repair-sources-candidate
  (completion-cache (make-hash-table :test #'equal))
  needs-reconciliation owned (next-id 0) (pending (make-hash-table :test #'eql)) (input ""))
(defvar gneiss-repl--session nil)
(defvar gneiss-repl--sending-input nil)
(defvar-local gneiss-repl--buffer-session nil)
(defvar-local gneiss-repl--last-synced-tick nil
  "Character modification tick of the last published full-module snapshot.")
(defvar-local gneiss-repl--staged-sync nil
  "Candidate ID (or published) and tick of a complete repair snapshot.")
(defvar-local gneiss-repl--staged-session nil
  "Session owning the complete repair snapshot.")
(define-error 'gneiss-repl-error "Gneiss server error")

(defun gneiss-repl--field (key fields)
  "Get KEY from wire FIELDS."
  (cadr (assq key fields)))
(defun gneiss-repl--format-error (err &optional compact)
  "Format a caught server ERR, using one line when COMPACT is set."
  (gneiss-repl--diagnostic-text (nth 2 err) (nthcdr 3 err) compact))

(defun gneiss-repl--diagnostic-text (summary fields compact)
  "Format SUMMARY and diagnostic FIELDS for a transcript or COMPACT echo."
  (let ((title (gneiss-repl--field 'title fields))
        (hint (gneiss-repl--field 'hint fields)))
    (concat (propertize (format "Error%s: %s" (if title (format " [%s]" title) "")
                                (if compact (string-join (split-string summary "\n" t) " ") summary))
                        'face 'error)
            (when (and hint (or (not compact)
                                (and (<= (length hint) 80) (not (string-match-p "\n" hint)))))
              (propertize (concat (if compact "  " "\n") "Hint: " hint) 'face 'shadow)))))

(defmacro gneiss-live--with-error-report (&rest body)
  "Present server errors from interactive BODY in the echo area."
  (declare (indent 0) (debug t))
  `(condition-case err
       (progn ,@body)
     (gneiss-repl-error
      (if (called-interactively-p 'any)
          (progn (message "%s" (gneiss-repl--format-error err t)) nil)
        (signal (car err) (cdr err))))))

(defmacro gneiss-repl--defcommand (name args doc interactive-form &rest body)
  "Define a command NAME with ARGS and DOC for live server requests.
INTERACTIVE-FORM reads its arguments.  BODY can still signal structured
errors to Lisp callers."
  (declare (indent defun) (doc-string 3) (debug defun))
  `(defun ,name ,args ,doc ,interactive-form
     (gneiss-live--with-error-report ,@body)))

(defun gneiss-repl--quote-string (string)
  "Quote STRING using the canonical Gneiss wire escapes."
  (concat "\"" (mapconcat (lambda (c)
                            (or (cdr (assq c '((?\\ . "\\\\") (?\" . "\\\"") (?\n . "\\n")
                                               (?\r . "\\r") (?\t . "\\t") (0 . "\\0"))))
                                (char-to-string c))) string "") "\""))
(defun gneiss-repl--encode (value)
  (cond ((stringp value) (gneiss-repl--quote-string value))
        ((consp value) (concat "(" (mapconcat #'gneiss-repl--encode value " ") ")"))
        (t (format "%s" value))))
(defun gneiss-repl--decode (wire)
  "Decode one canonical Gneiss WIRE form without Elisp reader semantics."
  (with-temp-buffer
    (insert wire)
    (goto-char (point-min))
    (cl-labels
        ((space () (skip-chars-forward " \t\r\n"))
         (fail () (error "Invalid Gneiss wire form at %d" (1- (point))))
         (string-value ()
           (forward-char)
           (let (chars closed)
             (while (and (not closed) (not (eobp)))
               (let ((c (char-after)))
                 (forward-char)
                 (cond
                  ((eq c ?\") (setq closed t))
                  ((eq c ?\\)
                   (when (eobp) (fail))
                   (setq c (char-after))
                   (forward-char)
                   (push
                    (pcase c
                      (?\\ ?\\) (?\" ?\") (?n ?\n) (?r ?\r) (?t ?\t) (?0 0)
                      (?u
                       (unless (looking-at "{\\([0-9a-fA-F]+\\)}") (fail))
                       (let ((code (string-to-number (match-string 1) 16)))
                         (goto-char (match-end 0))
                         (when (or (> code #x10ffff) (<= #xd800 code #xdfff)) (fail))
                         code))
                      (_ (fail))) chars))
                  (t (push c chars)))))
             (unless closed (fail))
             (apply #'string (nreverse chars))))
         (value ()
           (space)
           (pcase (char-after)
             ('nil (fail))
             (?\" (string-value))
             (?\(
              (forward-char)
              (space)
              (let (items)
                (while (not (eq (char-after) ?\)))
                  (push (value) items)
                  (space))
                (forward-char)
                (nreverse items)))
             (?\) (fail))
             (_
              (let ((start (point)))
                (skip-chars-forward "^()\" \t\r\n")
                (when (= start (point)) (fail))
                (let ((token (buffer-substring-no-properties start (point))))
                  (if (string-match-p "\\`-?[0-9]+\\'" token)
                      (string-to-number token)
                    (intern token))))))))
      (let ((result (value)))
        (space)
        (unless (eobp) (fail))
        result))))

(defun gneiss-repl--reconcile (s)
  "Refresh authoritative state after an interrupted mutation in S."
  (let* ((status (gneiss-repl-request-sync 'status nil s))
         (open (gneiss-repl--field 'open-candidates status)))
    (setf (gneiss-repl--session-generation s) (gneiss-repl--field 'gen status)
          (gneiss-repl--session-candidate s) (car open)
          (gneiss-repl--session-shelved-candidates s) (cdr open)
          (gneiss-repl--session-conditions s) nil
          (gneiss-repl--session-base-gen s) nil
          (gneiss-repl--session-module-list-generation s) nil
          (gneiss-repl--session-needs-reconciliation s) nil)
    (when open
      (condition-case err
          (let ((fields (gneiss-repl-request-sync
                         'candidate-status `((candidate . ,(car open))) s)))
            (gneiss-repl--observe s (cons 'updated fields)))
        (error
         (setf (gneiss-repl--session-needs-reconciliation s) t)
         (signal (car err) (cdr err)))))))

(defun gneiss-repl--current ()
  (let ((s (or gneiss-repl--buffer-session gneiss-repl--session)))
    (unless (and s (process-live-p (gneiss-repl--session-process s)))
      (user-error "No live Gneiss connection; use M-x gneiss-jack-in"))
    s))
(defun gneiss-live-format-buffer ()
  "Format this buffer through a live session, returning non-nil if connected.
Never save the buffer.  Server diagnostics leave its contents untouched."
  (let ((session (or gneiss-repl--buffer-session gneiss-repl--session)))
    (when (and session (process-live-p (gneiss-repl--session-process session)))
      (save-restriction
        (widen)
        (let* ((tick (buffer-chars-modified-tick))
               (source (buffer-substring-no-properties (point-min) (point-max)))
               (response
                (condition-case err
                    (gneiss-repl-request-sync 'format-source `((source . ,source)) session)
                  (gneiss-repl-error
                   (user-error "%s" (gneiss-repl--format-error err t)))))
               (formatted (gneiss-repl--field 'source (cdr response))))
          (unless (and (eq (car response) 'formatted) (stringp formatted))
            (user-error "Invalid formatter response"))
          (unless (= tick (buffer-chars-modified-tick))
            (user-error "Buffer changed while formatting; try again"))
          (let ((target (current-buffer)))
            (with-temp-buffer
              (insert formatted)
              (let ((replacement (current-buffer)))
                (with-current-buffer target
                  (with-suppressed-warnings ((obsolete replace-buffer-contents))
                    (replace-buffer-contents replacement))))))))
      t)))

(defun gneiss-repl--filter (process chunk)
  (let ((s (process-get process 'gneiss-session)) end)
    (setf (gneiss-repl--session-input s)
          (concat (gneiss-repl--session-input s) chunk))
    (while (setq end (string-match "\n" (gneiss-repl--session-input s)))
      (let ((line (substring (gneiss-repl--session-input s) 0 end)))
        ;; Consume before calling user code, which may wait for another response.
        (setf (gneiss-repl--session-input s)
              (substring (gneiss-repl--session-input s) (1+ end)))
        (condition-case err
            (let* ((response (gneiss-repl--decode line)) (id (nth 1 response))
                   (callback (gethash id (gneiss-repl--session-pending s))))
              (when callback
                (remhash id (gneiss-repl--session-pending s))
                (funcall callback (nth 2 response))))
          (gneiss-repl-error (message "%s" (gneiss-repl--format-error err t)))
          (error (message "Gneiss response: %s" (error-message-string err))))))))
(defun gneiss-repl--detach-buffers (s)
  (dolist (buffer (buffer-list))
    (with-current-buffer buffer
      (when (eq gneiss-repl--buffer-session s)
        (when (bound-and-true-p gneiss-live-mode) (gneiss-live-mode -1))
        (setq gneiss-repl--buffer-session nil)))))

(defun gneiss-repl--sentinel (process event)
  (unless (process-live-p process)
    (let ((s (process-get process 'gneiss-session)))
      (when s
        (let (callbacks)
          (maphash (lambda (_ cb) (push cb callbacks)) (gneiss-repl--session-pending s))
          (clrhash (gneiss-repl--session-pending s))
          (dolist (cb callbacks) (funcall cb `(err disconnected ,(string-trim event)))))
        (gneiss-repl--detach-buffers s)))))
(defun gneiss-repl-request (op fields callback &optional session)
  "Send OP with alist FIELDS; invoke CALLBACK with (ok PAYLOAD) or (err ...)."
  (let* ((s (or session (gneiss-repl--current)))
         (id (cl-incf (gneiss-repl--session-next-id s))))
    (when (and (gneiss-repl--session-needs-reconciliation s) (not (memq op '(status interrupt))))
      (gneiss-repl--reconcile s))
    (puthash id (lambda (response)
                  (when (eq (car response) 'ok)
                    (gneiss-repl--observe s (cadr response)))
                  (funcall callback response))
             (gneiss-repl--session-pending s))
    (condition-case err
        (process-send-string (gneiss-repl--session-process s)
                             (concat (gneiss-repl--encode
                                      (append (list 'req id op)
                                              (mapcar (lambda (f) (list (car f) (cdr f))) fields))) "\n"))
      (error (remhash id (gneiss-repl--session-pending s)) (signal (car err) (cdr err))))
    id))
(defun gneiss-repl-request-sync (op &optional fields session)
  "Send OP with FIELDS to SESSION and return its payload, with a timeout."
  (let* ((s (or session (gneiss-repl--current))) response done
         (timeout (if (eq op 'eval) gneiss-repl-eval-timeout gneiss-repl-request-timeout))
         (deadline (when timeout (+ (float-time) timeout)))
         (id (gneiss-repl-request op fields
                                  (lambda (r) (setq response r done t)) s)))
    (unwind-protect
        (progn
          (while (and (not done) (or (null deadline) (< (float-time) deadline)))
            (accept-process-output (gneiss-repl--session-process s) 0.05))
          (unless done (signal 'gneiss-repl-error '(timeout "Request timed out")))
          (if (eq (car response) 'ok)
              (cadr response)
            (signal 'gneiss-repl-error (cdr response))))
      (unless (or done (memq op '(status candidate-status type-at describe-symbol
                                        list-modules list-module list-roots inspect-root
                                        find-references completions format-source interrupt)))
        (setf (gneiss-repl--session-needs-reconciliation s) t))
      (remhash id (gneiss-repl--session-pending s))
      (when (and (not done) (not (eq op 'interrupt))
                 (process-live-p (gneiss-repl--session-process s)))
        ;; Bypass reconciliation: its status request would wait behind the eval
        ;; that this out-of-band request must first stop.  Preserve the quit or
        ;; timeout even if the process exits while sending the interrupt.
        (ignore-errors (gneiss-repl-request 'interrupt nil #'ignore s))))))
(defun gneiss-repl--observe (s payload)
  (let* ((tag (car-safe payload))
         (fields (if (symbolp tag) (cdr payload) payload))
         (gen (gneiss-repl--field 'gen fields)))
    (when gen (setf (gneiss-repl--session-generation s) gen))
    (when (memq tag '(needs-repair updated rebased))
      (let ((id (gneiss-repl--field 'candidate fields))
            (temporary (and (eq tag 'needs-repair)
                            (not (gneiss-repl--session-candidate s))
                            (gneiss-repl--compile-errors-p fields))))
        (setf (gneiss-repl--session-candidate s) id
              (gneiss-repl--session-base-gen s) (gneiss-repl--field 'base-gen fields)
              (gneiss-repl--session-shelved-candidates s)
              (delete id (gneiss-repl--session-shelved-candidates s)))
        (if temporary
            (setf (gneiss-repl--session-conditions s) (gneiss-repl--field 'conditions fields))
          (gneiss-repl--repair-buffer s fields))))
    (when (memq tag '(committed discarded shelved))
      (let ((id (or (gneiss-repl--field 'candidate fields)
                    (gneiss-repl--session-candidate s))))
        (when (eq tag 'committed)
          (dolist (buffer (buffer-list))
            (with-current-buffer buffer
              (when (and (eq gneiss-repl--staged-session s)
                         (equal (car gneiss-repl--staged-sync) id))
                (setcar gneiss-repl--staged-sync 'published)))))
        (setf (gneiss-repl--session-shelved-candidates s)
              (delete id (gneiss-repl--session-shelved-candidates s)))
        (when (eq tag 'shelved)
          (push id (gneiss-repl--session-shelved-candidates s)))
        (setf (gneiss-repl--session-candidate s) nil
              (gneiss-repl--session-conditions s) nil
              (gneiss-repl--session-repair-index s) nil)
        (when-let* ((buffer (get-buffer "*gneiss-repair*")))
          (quit-windows-on buffer)
          (bury-buffer buffer))))
    (when (eq tag 'published)
      (when-let* ((buffer (get-buffer "*gneiss-errors*")))
        (quit-windows-on buffer)
        (bury-buffer buffer)))
    (force-mode-line-update t)
    (when (and gen (not gneiss-repl--sending-input))
      (gneiss-repl--refresh-prompt s))))
(defun gneiss-repl--command ()
  "Return command list for the configured Gneiss executable."
  (list (gneiss-mode--resolve-executable)))
(defun gneiss-live--module (&optional explicit-only)
  "Return the current module, falling back to REPL scope unless EXPLICIT-ONLY."
  (if (derived-mode-p 'gneiss-repl-mode)
      (unless explicit-only
        (let ((s (or gneiss-repl--buffer-session gneiss-repl--session)))
          (if s (gneiss-repl--session-module s) "user")))
    (save-excursion
      (goto-char (point-min))
      (if (re-search-forward "^[ \t]*(module[ \t\n]+\\([^ \t\n()]+\\)" nil t)
          (match-string-no-properties 1)
        (unless explicit-only
          (if gneiss-repl--session (gneiss-repl--session-module gneiss-repl--session) "user"))))))
(defun gneiss-repl--attach (s process)
  (setf (gneiss-repl--session-process s) process)
  (setq gneiss-repl--session s)
  (process-put process 'gneiss-session s)
  (set-process-query-on-exit-flag process nil)
  (set-process-coding-system process 'utf-8-unix 'utf-8-unix)
  (set-process-filter process #'gneiss-repl--filter)
  (set-process-sentinel process #'gneiss-repl--sentinel)
  (with-current-buffer (get-buffer-create "*gneiss-repl*")
    (gneiss-repl-mode)
    (setq gneiss-repl--buffer-session s)
    (set-process-buffer process (current-buffer))
    (set-marker (process-mark process) (point-max)))
  (condition-case err
      (let* ((status (gneiss-repl-request-sync 'status nil s))
             (open-candidates (gneiss-repl--field 'open-candidates status)))
        (gneiss-repair--refresh-modules s)
        (let* ((modules (gneiss-repl--session-module-list s))
               (source-module (gneiss-live--module t)))
          (unless (assoc (gneiss-repl--session-module s) modules)
            ;; A manifest entry may replace the default user module entirely.
            (setf (gneiss-repl--session-module s)
                  (or (car (assoc source-module modules))
                      (car (cl-find-if (lambda (module)
                                         (not (string-prefix-p "gneiss." (car module))))
                                       modules))
                      (caar modules) "user"))
            (gneiss-repl--refresh-prompt s)))
        (dolist (b (buffer-list))
          (with-current-buffer b (gneiss-repl--maybe-enable)))
        (pop-to-buffer "*gneiss-repl*")
        (when open-candidates
          (setf (gneiss-repl--session-candidate s) (car open-candidates))
          (gneiss-live-show-repair))
        s)
    (error
     ;; Stderr uses a separate pipe; drain pending output before reporting exit.
     (accept-process-output nil 0.05)
     (delete-process process)
     (let ((stderr (and (gneiss-repl--session-owned s)
                        (get-buffer "*gneiss-server-stderr*"))))
       (if (and stderr (with-current-buffer stderr (> (buffer-size) 0)))
           (let ((message (with-current-buffer stderr (string-trim (buffer-string)))))
             (display-buffer stderr)
             (signal (car err) (append (cdr err) (list message))))
         (signal (car err) (cdr err)))))))
;;;###autoload
(defun gneiss-jack-in (&optional root file)
  "Start a stdio server for ROOT, optionally loading FILE.
Use the project default entry or user; with a prefix load the current file."
  (interactive (list nil (and current-prefix-arg buffer-file-name)))
  (gneiss-live--with-error-report
    (let* ((root (file-name-as-directory (expand-file-name (or root (gneiss-mode--project-root (or file buffer-file-name))))))
           (module (if file (gneiss-live--module) "user")) (default-directory root)
           (s (gneiss-repl--make-session :root root :module module :owned t))
           (args (append (gneiss-mode--sysroot-args)
                         (cl-loop for path in (gneiss-mode--source-directories root)
                                  append (list "--root" path)))))
      (when gneiss-repl--session (gneiss-disconnect))
      (with-current-buffer (get-buffer-create "*gneiss-server-stderr*")
        (let ((inhibit-read-only t)) (erase-buffer)))
      (gneiss-repl--attach s
                           (make-process :name "gneiss" :command (append (gneiss-repl--command)
                                                                         '("serve" "--stdio") args (and file (list file)))
                                         :connection-type 'pipe :coding 'utf-8-unix
                                         :stderr (get-buffer-create "*gneiss-server-stderr*") :noquery t)))))

;;;###autoload
(defun gneiss-connect (host port &optional root)
  "Connect to a running server at HOST and PORT for ROOT."
  (interactive (list (read-string "Host: " "127.0.0.1") (read-number "Port: ")))
  (gneiss-live--with-error-report
    (let ((module (gneiss-live--module))
          (root (file-name-as-directory (expand-file-name (or root (gneiss-mode--project-root buffer-file-name))))))
      (when gneiss-repl--session (gneiss-disconnect))
      (gneiss-repl--attach (gneiss-repl--make-session :root root :module module)
                           (open-network-stream "gneiss" nil host port :type 'plain)))))

(defun gneiss-disconnect ()
  "Shut down an owned server, or close a network connection."
  (interactive)
  (let ((s gneiss-repl--session))
    (when s
      (let ((p (gneiss-repl--session-process s)))
        (if (= (length s) (length (gneiss-repl--make-session)))
            (when (and (process-live-p p) (gneiss-repl--session-owned s))
              (ignore-errors (gneiss-repl-request-sync 'shutdown nil s))
              (let ((deadline (+ (float-time) 1)))
                (while (and (process-live-p p) (< (float-time) deadline))
                  (accept-process-output p 0.05))))
          ;; Old filters and sentinels read slots which may have moved.
          (when (process-live-p p)
            (set-process-filter p #'ignore)
            (set-process-sentinel p #'ignore))
          (gneiss-repl--detach-buffers s))
        (when (process-live-p p) (delete-process p)))
      (setq gneiss-repl--session nil))))
;;;###autoload
(defun gneiss-switch-to-repl ()
  "Display the REPL, starting a server if needed."
  (interactive)
  (gneiss-live--with-error-report
    (if (and gneiss-repl--session (process-live-p (gneiss-repl--session-process gneiss-repl--session)))
        (pop-to-buffer "*gneiss-repl*") (gneiss-jack-in))))

(gneiss-repl--defcommand gneiss-live-switch-to-repl (&optional force)
  "Visit the REPL in this buffer's module if loaded.
With prefix argument FORCE, select the module even if it is not loaded."
  (interactive "P")
  (let ((module (gneiss-live--module t))
        (s (gneiss-repl--current)))
    (when module
      (unless force (gneiss-repair--refresh-modules s))
      (when (or force (assoc module (gneiss-repl--session-module-list s)))
        (setf (gneiss-repl--session-module s) module)
        (gneiss-repl--refresh-prompt s)))
    (pop-to-buffer (process-buffer (gneiss-repl--session-process s)))))

(defun gneiss-repl--prompt (s)
  (format "%s[g%s%s]> " (gneiss-repl--session-module s) (gneiss-repl--session-generation s)
          (if (gneiss-repl--session-candidate s)
              (format " c#%s" (gneiss-repl--session-candidate s)) "")))
(defun gneiss-repl--refresh-prompt (s)
  (let ((p (gneiss-repl--session-process s)))
    (when (and p (buffer-live-p (process-buffer p)))
      (with-current-buffer (process-buffer p)
        (let ((inhibit-read-only t)
              (inhibit-field-text-motion t))
          (save-excursion
            (goto-char (process-mark p))
            (beginning-of-line)
            (cond
             ((looking-at comint-prompt-regexp)
              (let ((beg (match-beginning 0))
                    (end (match-end 0)))
                (delete-region beg end)
                (goto-char beg)
                (insert (propertize (gneiss-repl--prompt s)
                                    'field 'output
                                    'font-lock-face 'comint-highlight-prompt
                                    'rear-nonsticky t))
                (set-marker (process-mark p) (point))))
             ((= (point) (point-max))
              (comint-output-filter p (gneiss-repl--prompt s))))))))))
(defun gneiss-repl--top-level-form-p (source)
  "Return non-nil when SOURCE begins with a top-level definition or declaration."
  (with-temp-buffer
    (set-syntax-table gneiss-mode-syntax-table)
    (insert source)
    (goto-char (point-min))
    (forward-comment (point-max))
    (looking-at "(\\(?:define\\|define-fn\\|define-test\\|define-type\\|define-record\\|define-syntax\\|define-sig\\|define-struct\\|define-functor\\|decl\\)[ \t\n([]")))
(defun gneiss-repl--compile-errors-p (fields)
  (let ((conditions (gneiss-repl--field 'conditions fields)))
    (and conditions (cl-every (lambda (item) (eq (car item) 'compile-error)) conditions))))

(defun gneiss-repl--publish (s op fields)
  "Submit a fresh publication and present compile-only failures as diagnostics."
  (let* ((fresh (not (gneiss-repl--session-candidate s)))
         (result (gneiss-repl-request-sync op fields s))
         (data (cdr result)))
    (cond ((and fresh (eq (car result) 'needs-repair) (gneiss-repl--compile-errors-p data))
           (gneiss-repl-request-sync 'repair-discard
                                     `((candidate . ,(gneiss-repl--field 'candidate data))
                                       (expected-gen . ,(gneiss-repl--field 'base-gen data))) s)
           (gneiss-errors--display s (gneiss-repl--field 'conditions data))
           (cons 'compile-errors data))
          (t
           (when (eq (car result) 'needs-repair) (gneiss-repair--refresh-modules s))
           result))))

(defun gneiss-repl--publish-text (payload)
  "Format a live publication or repair PAYLOAD for display."
  (let* ((tag (car-safe payload))
         (fields (if (symbolp tag) (cdr payload) payload)))
    (pcase tag
      ('compile-errors
       (let ((diagnostic (cdar (gneiss-repl--field 'conditions fields))))
         (gneiss-repl--diagnostic-text (gneiss-repl--field 'message diagnostic)
                                       diagnostic (not gneiss-repl--sending-input))))
      ('published
       (let ((gen (gneiss-repl--field 'gen fields))
             (updated (gneiss-repl--field 'updated-defs fields)))
         (if updated
             (format "=> published gen %s (%s)" gen (mapconcat #'identity updated ", "))
           (format "=> published gen %s (unchanged)" gen))))
      ('needs-repair
       (format "=> needs repair: candidate #%s (base gen %s)"
               (gneiss-repl--field 'candidate fields)
               (gneiss-repl--field 'base-gen fields)))
      ('updated
       (let ((count (length (gneiss-repl--field 'conditions fields)))
             (id (gneiss-repl--field 'candidate fields)))
         (if (= count 0)
             (format "=> staged in candidate #%s — READY TO COMMIT — press C-c C-p c" id)
           (format "=> staged in candidate #%s (%d condition(s) remaining)" id count))))
      ('shelved
       (format "=> shelved candidate #%s (use C-c C-p b to rebase & resume)"
               (gneiss-repl--field 'candidate fields)))
      ('committed
       (format "=> committed gen %s" (gneiss-repl--field 'gen fields)))
      (_ (format "=> %S" payload)))))
(defun gneiss-repl--eval-result (payload)
  (format "=> %s : %s" (gneiss-repl--field 'value payload) (gneiss-repl--field 'ty payload)))

(defun gneiss-repl--test-entries (payload)
  "Return the individual test entries from a `run-tests' PAYLOAD."
  (seq-filter (lambda (item) (eq (car-safe item) 'test)) (cdr payload)))

(defun gneiss-repl--tests-summary (payload)
  "Format counts from a `run-tests' PAYLOAD."
  (format "tests: %s passed, %s failed, %s cached, %s executed (%sms)"
          (gneiss-repl--field 'passed payload)
          (gneiss-repl--field 'failed payload)
          (gneiss-repl--field 'cached payload)
          (gneiss-repl--field 'executed payload)
          (gneiss-repl--field 'elapsed-ms payload)))

(defun gneiss-repl--test-diagnostics (payload)
  "Convert failed tests in PAYLOAD to clickable compile-error conditions."
  (delq nil
        (mapcar
         (lambda (item)
           (when (equal (gneiss-repl--field 'status item) 'fail)
             `(compile-error
               (location ,(gneiss-repl--field 'location item))
               (title "TEST FAILURE")
               (message ,(or (gneiss-repl--field 'reason item) "test failed"))
               (span ,(gneiss-repl--field 'span item)))))
         (gneiss-repl--test-entries payload))))

(defun gneiss-repl--present-tests (s payload)
  "Show test failures in S and return the one-line test summary."
  (let ((failures (gneiss-repl--test-diagnostics payload)))
    (when failures
      (gneiss-errors--display s failures "Gneiss test failures")))
  (gneiss-repl--tests-summary payload))

(gneiss-repl--defcommand gneiss-repl-run-tests (&optional all)
  "Run cached pure live tests for the current module.
With prefix argument ALL, run the full suite over all loaded modules."
  (interactive "P")
  (let* ((s (gneiss-repl--current))
         (module (unless all (gneiss-live--module)))
         (fields (if all
                     '((only-affected . false))
                   `((module . ,module))))
         (payload (gneiss-repl-request-sync 'run-tests fields s)))
    (message "%s" (gneiss-repl--present-tests s payload))
    payload))

(defun gneiss-repl--eval-output (payload)
  "Format captured streams in PAYLOAD, each ending on its own line."
  (mapconcat (lambda (key)
               (let ((text (gneiss-repl--field key payload)))
                 (if (or (null text) (string-empty-p text)) ""
                   (concat text (unless (string-suffix-p "\n" text) "\n")))))
             '(stdout stderr) ""))

(defun gneiss-repl--insert-output (process output)
  "Insert buffer evaluation OUTPUT before PROCESS's REPL prompt."
  (with-current-buffer (process-buffer process)
    (save-excursion
      (goto-char (process-mark process))
      (let ((inhibit-read-only t) (inhibit-field-text-motion t))
        (beginning-of-line)
        (insert-before-markers (propertize output 'field 'output 'rear-nonsticky t))))))

(defconst gneiss-repl--help
  ",help  ,status  ,modules  ,module <name>  ,load <path>
,bind <name> <expr>  ,release <name>  ,roots  ,inspect <root>
,doc <symbol>  ,gc  ,test [<module> | --all | --fresh]  ,repair (opens checklist)  ,quit  ,shutdown"
  "Concise shared comma-command summary.")

(defun gneiss-repl--meta-argument (command argument)
  "Require a nonempty ARGUMENT for COMMAND."
  (when (string-empty-p (string-trim argument))
    (user-error "Missing argument for ,%s" command))
  argument)

(defun gneiss-repl--meta-command (s input)
  "Handle comma INPUT in S without rewriting expression text.
Return `disconnected' when the command closes the connection."
  (unless (string-match "\\`,\\([^ \t\n]+\\)\\(?:[ \t\n]+\\)?" input)
    (user-error "Missing comma-command"))
  (let* ((command (match-string 1 input))
         (argument (substring input (match-end 0)))
         (module (gneiss-repl--session-module s)))
    (when (and (member command '("help" "status" "modules" "roots" "gc" "repair" "quit" "shutdown"))
               (not (string-empty-p (string-trim argument))))
      (user-error ",%s takes no arguments" command))
    (when (member command '("module" "release" "inspect" "doc"))
      (setq argument (string-trim argument))
      (gneiss-repl--meta-argument command argument)
      (when (string-match-p "[ \t\n]" argument)
        (user-error ",%s requires exactly one argument" command)))
    (pcase command
      ("help" gneiss-repl--help)
      ("status" (format "module %s\n%S" module (gneiss-repl-request-sync 'status nil s)))
      ("module"
       (gneiss-repl--meta-argument command argument)
       (gneiss-repair--refresh-modules s)
       (unless (assoc argument (gneiss-repl--session-module-list s))
         (user-error "Unknown loaded module: %s" argument))
       (setf (gneiss-repl--session-module s) argument)
       argument)
      ("bind"
       (unless (string-match "\\`\\([^ \t\n]+\\)[ \t\n]+" argument)
         (user-error "Usage: ,bind <name> <expr>"))
       (let ((name (match-string 1 argument))
             (expression (substring argument (match-end 0))))
         (when (string-empty-p (string-trim expression))
           (user-error "Usage: ,bind <name> <expr>"))
         (let ((result (gneiss-repl-request-sync
                        'eval `((module . ,module) (expr . ,expression) (bind-root . ,name)) s)))
           (concat (gneiss-repl--eval-output result) (gneiss-repl--eval-result result)))))
      ("load"
       (let* ((path (expand-file-name (gneiss-repl--meta-argument command argument)
                                      (gneiss-repl--session-root s)))
              (source (with-temp-buffer (insert-file-contents path) (buffer-string))))
         (gneiss-repl--publish-text
          (if (gneiss-repl--session-candidate s)
              (let* ((source-module (with-temp-buffer (insert source) (gneiss-live--module t)))
                     (key (progn
                            (gneiss-repair--refresh-modules s)
                            (if (assoc source-module (gneiss-repl--session-module-list s))
                                source-module
                              ;; Broken startup sources may have no loaded module.
                              path))))
                (gneiss-repair--request 'repair-edit `((edits . ((,key ,source))))))
            (gneiss-repl--publish s 'load-module `((path . ,path) (source . ,source)))))))
      ("release"
       (format "%S" (gneiss-repl-request-sync
                      'release-root `((root . ,(gneiss-repl--meta-argument command argument))) s)))
      ("inspect" (gneiss-live-inspect-root (gneiss-repl--meta-argument command argument)) "")
      ("doc" (gneiss-live-describe-symbol (gneiss-repl--meta-argument command argument)) "")
      ("test"
       (let* ((argument (string-trim argument))
              (fields (cond ((string-empty-p argument) `((module . ,module)))
                            ((equal argument "--all") '((only-affected . false)))
                            ((equal argument "--fresh") '((fresh . true)))
                            ((string-match-p "[ \t\n]" argument)
                             (user-error ",test takes at most one argument"))
                            (t `((module . ,argument)))))
              (payload (gneiss-repl-request-sync 'run-tests fields s)))
         (gneiss-repl--present-tests s payload)))
      ("repair" (gneiss-live-show-repair) "")
      ((or "quit" "shutdown")
       (when (equal command "shutdown")
         (gneiss-repl-request-sync 'shutdown nil s)
         ;; The explicit request already shut down an owned server too.
         (setf (gneiss-repl--session-owned s) nil))
       (let ((gneiss-repl--session s)) (gneiss-disconnect))
       (when (eq gneiss-repl--session s) (setq gneiss-repl--session nil))
       'disconnected)
      (_ (format "%S" (gneiss-repl-request-sync
                         (or (cdr (assoc command '(("roots" . list-roots)
                                                   ("modules" . list-modules) ("gc" . gc-revisions))))
                             (user-error "Unknown meta-command: %s" command)) nil s))))))

(defun gneiss-repl--input-sender (process input)
  (let* ((s (process-get process 'gneiss-session))
         (module (gneiss-repl--session-module s))
         (gneiss-repl--sending-input t)
         disconnected)
    (unwind-protect
        (condition-case err
            (let ((output
                   (cond
                    ((string-prefix-p "," input) (gneiss-repl--meta-command s input))
                    ((gneiss-repl--top-level-form-p input)
                     (gneiss-repl--publish-text
                      (if (gneiss-repl--session-candidate s)
                          (gneiss-repair--request 'repair-define-form `((module . ,module) (source . ,input)))
                        (gneiss-repl--publish s 'define-form `((module . ,module) (source . ,input))))))
                    (t
                     (let ((result (gneiss-repl-request-sync 'eval
                                                             `((module . ,module) (expr . ,input)) s)))
                       (concat (gneiss-repl--eval-output result) (gneiss-repl--eval-result result)))))))
              (if (eq output 'disconnected)
                  (setq disconnected t)
                (comint-output-filter process (concat output "\n"))))
          (gneiss-repl-error (when (process-live-p process)
                               (comint-output-filter process (concat (gneiss-repl--format-error err) "\n"))))
          (error (when (process-live-p process)
                   (comint-output-filter process (concat (error-message-string err) "\n")))))
      (when (and (not disconnected) (process-live-p process))
        (comint-output-filter process (gneiss-repl--prompt s))))))
(defun gneiss-repl-interrupt ()
  "Request cooperative interruption of the current REPL computation."
  (interactive)
  (gneiss-repl-request 'interrupt nil #'ignore)
  (message "Interrupt requested..."))

(defvar gneiss-repl-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "C-c C-c") #'gneiss-repl-interrupt)
    (define-key map (kbd "C-c C-t") #'gneiss-repl-run-tests)
    map)
  "Keymap for `gneiss-repl-mode'.")

(define-derived-mode gneiss-repl-mode comint-mode "Gneiss-REPL"
  "Interactive Gneiss evaluation."
  :syntax-table gneiss-mode-syntax-table
  (setq-local font-lock-defaults '(gneiss-mode-font-lock-keywords))
  (setq-local comint-prompt-regexp "^[^\n]*\\[g[0-9]+\\(?: c#[0-9]+\\)?\\]> ")
  (setq-local comint-input-sender #'gneiss-repl--input-sender)
  (setq-local syntax-propertize-function #'gneiss-mode--syntax-propertize-function)
  (add-hook 'syntax-propertize-extend-region-functions
            #'syntax-propertize-multiline nil t)
  (add-hook 'syntax-propertize-extend-region-functions
            #'syntax-propertize-wholelines nil t)
  (add-hook 'completion-at-point-functions #'gneiss-live-completion-at-point nil t)
  (add-hook 'eldoc-documentation-functions #'gneiss-live-eldoc-function nil t)
  (add-hook 'xref-backend-functions #'gneiss-live--xref-backend nil t))

(defun gneiss-live--byte-offset ()
  "Return the zero-based UTF-8 byte offset at point, ignoring narrowing."
  (save-restriction (widen)
                    (string-bytes (encode-coding-string (buffer-substring-no-properties (point-min) (point)) 'utf-8))))
(defun gneiss-live--def-name-at-point ()
  "If point is at a `define' or `define-fn' form, return its defined name."
  (cond
   ((looking-at "(define[ \t\n]+[([]\\([^]()[ \t\n]+\\)")
    (match-string-no-properties 1))
   ((looking-at "(\\(?:define\\|define-fn\\)[ \t\n]+\\([^]()[ \t\n]+\\)")
    (match-string-no-properties 1))))
(defun gneiss-live--form-source ()
  "Extract the file-top-level form at point with any paired decl and docs.
Nested structure and functor members remain part of their enclosing form."
  (save-excursion
    (let ((origin (point)) start end name)
      (goto-char (point-min))
      (condition-case nil
          (catch 'found
            (while (not (eobp))
              (forward-comment (point-max))
              (when (or (eobp) (> (point) origin))
                (user-error "No complete top-level form at point"))
              (setq start (point))
              (forward-sexp)
              (setq end (point))
              (when (<= end start)
                (user-error "No complete top-level form at point"))
              (when (and (<= start origin) (<= origin end))
                (throw 'found t)))
            (user-error "No complete top-level form at point"))
        (scan-error (user-error "No complete top-level form at point")))
      (goto-char start)
      (cond
       ;; On a define/define-fn: pull in an immediately preceding matching decl.
       ((setq name (gneiss-live--def-name-at-point))
        (condition-case nil
            (progn (backward-sexp)
                   (when (looking-at (concat "(decl[ \t\n]+" (regexp-quote name) "\\_>"))
                     (setq start (point))))
          (scan-error nil)))
       ;; On a decl: also include an immediately following matching define/define-fn.
       ((looking-at "(decl[ \t\n]+\\([^]()[ \t\n]+\\)\\_>")
        (setq name (match-string-no-properties 1))
        (goto-char end)
        (forward-comment (point-max))
        (when (equal (gneiss-live--def-name-at-point) name)
          (condition-case nil
              (progn (forward-sexp) (setq end (point)))
            (scan-error nil)))))
      (goto-char start) (beginning-of-line)
      (while (and (> (point) (point-min))
                  (save-excursion (forward-line -1) (looking-at "[ \t]*;")))
        (forward-line -1) (setq start (point)))
      (buffer-substring-no-properties start end))))
(defun gneiss-live--eval-expression (source module)
  "Evaluate SOURCE in active MODULE, showing output and the result."
  (let* ((result (gneiss-repl-request-sync 'eval `((module . ,module) (expr . ,source))))
         (output (gneiss-repl--eval-output result)))
    (unless (string-empty-p output)
      (gneiss-repl--insert-output (gneiss-repl--session-process (gneiss-repl--current)) output))
    (message "%s" (gneiss-repl--eval-result result))
    result))

(defun gneiss-live--send-source (source &optional repair)
  "Send SOURCE as top-level definition(s) or an expression in this module."
  (let ((module (gneiss-live--module)))
    (if (gneiss-repl--top-level-form-p source)
        (gneiss-live--send-definition source repair)
      (gneiss-live--eval-expression source module))))
(gneiss-repl--defcommand gneiss-live-define-form (&optional repair)
  "Publish the top-level form at point; stage it if REPAIR is non-nil."
  (interactive)
  (gneiss-live--send-definition (gneiss-live--form-source) repair))

(defun gneiss-live--send-definition (source repair)
  (let* ((s (gneiss-repl--current))
         (module (gneiss-live--module))
         (fields `((module . ,module) (source . ,source)))
         (result (if (or repair (gneiss-repair--buffer-in-candidate-p s))
                     (gneiss-repair--request 'repair-define-form fields)
                   (gneiss-repl--publish s 'define-form fields))))
    (when (eq (car result) 'needs-repair)
      (gneiss-repair--record-source s module buffer-file-name))
    (message "%s" (gneiss-repl--publish-text result))
    result))
(gneiss-repl--defcommand gneiss-live-eval-region (start end)
  "Send region START..END to the live server (forms or expression)."
  (interactive "r")
  (gneiss-live--send-source (buffer-substring-no-properties start end)))

(gneiss-repl--defcommand gneiss-live-repair-define-form ()
  "Stage the source form at point in the active candidate."
  (interactive) (gneiss-live-define-form t))

(gneiss-repl--defcommand gneiss-live-load-module ()
  "Publish the entire current buffer, retaining its file path."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (tick (buffer-chars-modified-tick))
         (source (save-restriction (widen) (buffer-substring-no-properties (point-min) (point-max))))
         (key (or buffer-file-name (gneiss-live--module)))
         (result (if (gneiss-repair--buffer-in-candidate-p s)
                     (gneiss-repair--request 'repair-edit `((edits . ((,key ,source)))))
                   (gneiss-repl--publish s 'load-module
                    (append (and buffer-file-name `((path . ,buffer-file-name)))
                            `((source . ,source)))))))
    (when (eq (car result) 'needs-repair)
      (gneiss-repair--record-source s (gneiss-live--module t) buffer-file-name))
    (when (eq (car result) 'updated)
      (setq gneiss-repl--staged-session s
            gneiss-repl--staged-sync (cons (gneiss-repl--session-candidate s) tick)))
    (when (eq (car result) 'published)
      (setq gneiss-repl--last-synced-tick tick
            gneiss-repl--staged-sync nil)
      (setf (gneiss-repl--session-module s) (gneiss-live--module))
      (gneiss-repl--refresh-prompt s))
    (message "%s" (gneiss-repl--publish-text result))
    result))

(gneiss-repl--defcommand gneiss-live-eval-last-sexp ()
  "Evaluate the sexp immediately before point in this module.
Top-level definitions route to `define-form' (or the active repair candidate)."
  (interactive)
  (gneiss-live--send-source
   (buffer-substring-no-properties (save-excursion (backward-sexp) (point)) (point))))

(gneiss-repl--defcommand gneiss-live-type-at-point ()
  "Display the innermost verified type at this UTF-8 byte offset."
  (interactive)
  (let ((result (gneiss-repl-request-sync 'type-at
                                          `((module . ,(gneiss-live--module)) (offset . ,(gneiss-live--byte-offset))))))
    (message "%s" (gneiss-repl--field 'ty result)) result))

(defun gneiss-repl--render (value &optional depth)
  "Render structured VALUE with navigation buttons at DEPTH."
  (let ((depth (or depth 0)))
    (cond
     ((and (consp value) (symbolp (car value)))
      (insert (make-string depth ?\s) (symbol-name (car value)) ": ")
      (pcase (car value)
        ('gc-id (let ((id (cadr value)))
                  (if id (insert-text-button (format "%s" id) 'follow-link t
                                             'action (lambda (_) (gneiss-repl--inspect 'inspect-gc `((gc-id . ,id)))))
                    (insert "nil"))))
        ('location (let* ((loc (cadr value)) (path (gneiss-repl--field 'path loc)))
                     (if path (insert-text-button
                               (format "%s:%s:%s" path (gneiss-repl--field 'line loc) (gneiss-repl--field 'col loc))
                               'follow-link t 'action (lambda (_)
                                                        (find-file path) (goto-char (point-min))
                                                        (forward-line (1- (gneiss-repl--field 'line loc)))
                                                        (move-to-column (1- (gneiss-repl--field 'col loc)))))
                       (insert (format "%S" loc)))))
        (_ (if (or (consp (cadr value)) (cddr value))
               (progn (insert "\n") (dolist (v (cdr value)) (gneiss-repl--render v (+ depth 2))))
             (insert (format "%s" (cadr value))))))
      (insert "\n"))
     ((consp value) (dolist (v value) (gneiss-repl--render v depth)))
     (t (insert (make-string depth ?\s) (format "%s\n" value))))))
(defun gneiss-repl--display (name title data &optional mode)
  (let ((s (gneiss-repl--current)))
    (with-current-buffer (get-buffer-create name)
      (funcall (or mode #'special-mode))
      (setq gneiss-repl--buffer-session s)
      (let ((inhibit-read-only t))
        (erase-buffer) (insert title "\n\n") (gneiss-repl--render data) (goto-char (point-min))))
    (pop-to-buffer name)))
(gneiss-repl--defcommand gneiss-live-describe-symbol (&optional name)
  "Describe NAME, defaulting to the symbol at point."
  (interactive)
  (let* ((name (or name (thing-at-point 'symbol t) (read-string "Symbol: ")))
         (info (gneiss-repl-request-sync 'describe-symbol `((module . ,(gneiss-live--module)) (name . ,name)))))
    (gneiss-repl--display "*gneiss-doc*"
                          (format "%s : %s" (gneiss-repl--field 'canonical-name info) (gneiss-repl--field 'ty info)) info)
    info))

(defun gneiss-repl--dispatch-summary (data)
  "Explain the live dispatch behavior of the inspected value in DATA."
  (let ((def (gneiss-repl--field 'def data))
        (revision (gneiss-repl--field 'revision data))
        (active (gneiss-repl--field 'active-revision data)))
    (pcase (gneiss-repl--field 'kind data)
      ('global (format "\n%s follows the active generation (revision %s)." def revision))
      ('closure
       (when-let* ((status (gneiss-repl--field 'code-status data)))
         (concat "\n"
                 (pcase status
                   ('current (format "Current code for %s (active revision %s)." def active))
                   ('pinned-older (format "Pinned to older revision %s of %s (active revision %s)."
                                         revision def active))
                   ('pinned-removed (format "Pinned to revision %s of removed definition %s." revision def))
                   ('anonymous "Anonymous closure."))
                 "\n"
                 (if-let* ((globals (gneiss-repl--field 'calls-globals data)))
                     (format "Calls through the active generation: %s." (string-join globals ", "))
                   "The closure body calls no live globals.")))))))

(defun gneiss-repl--inspect (op fields)
  (let ((data (gneiss-repl-request-sync op fields)))
    (gneiss-repl--display "*gneiss-inspect*" (concat "Gneiss value" (gneiss-repl--dispatch-summary data)) data)
    data))
(defun gneiss-repl--read-root ()
  (completing-read "Root: " (mapcar (lambda (r) (gneiss-repl--field 'name (cdr r)))
                                    (gneiss-repl-request-sync 'list-roots)) nil t))
(gneiss-repl--defcommand gneiss-live-inspect-root (&optional root)
  "Inspect ROOT and its captures, provenance and retaining paths."
  (interactive)
  (gneiss-repl--inspect 'inspect-root `((root . ,(or root (gneiss-repl--read-root))))))

(gneiss-repl--defcommand gneiss-live-gc-revisions ()
  "Collect unreachable values, code and revisions."
  (interactive)
  (let ((report (gneiss-repl-request-sync 'gc-revisions)))
    (message "Gneiss GC: %S" report) report))

(defun gneiss-live-eldoc-function (callback &rest _ignored)
  "Asynchronously call CALLBACK with lexical type or global documentation."
  (when-let* ((s (ignore-errors (gneiss-repl--current))))
    (let* ((module (gneiss-live--module))
           (name (thing-at-point 'symbol t))
           (describe
            (lambda (&optional lexical-type)
              (if (not name)
                  (funcall callback lexical-type)
                (gneiss-repl-request
                 'describe-symbol `((module . ,module) (name . ,name))
                 (lambda (r)
                   (if (eq (car r) 'ok)
                       (let* ((info (cadr r)) (doc (gneiss-repl--field 'doc info)))
                         (funcall callback
                                  (concat (gneiss-repl--field 'canonical-name info) " : "
                                          (or lexical-type (gneiss-repl--field 'ty info) "type")
                                          (and doc (concat " — " (car (split-string doc "\n")))))))
                     (funcall callback lexical-type))) s)))))
      (cond
       ((derived-mode-p 'gneiss-repl-mode)
        (let* ((proc (gneiss-repl--session-process s))
               (limit (if proc (marker-position (process-mark proc)) (point-min))))
          (if (and (>= (point) limit) name)
              (funcall describe)
            (funcall callback nil))))
       ((and gneiss-repl--last-synced-tick
             (= gneiss-repl--last-synced-tick (buffer-chars-modified-tick)))
        (gneiss-repl-request
         'type-at `((module . ,module) (offset . ,(gneiss-live--byte-offset)))
         (lambda (r)
           (let* ((info (and (eq (car r) 'ok) (cadr r)))
                  (ty (gneiss-repl--field 'ty info))
                  (symbol (gneiss-repl--field 'symbol info)))
             (cond ((and ty (stringp symbol)) (funcall describe ty))
                   (ty (funcall callback ty))
                   (t (funcall describe))))) s))
       (t
        ;; Without a current snapshot even a global lookup could mask a local.
        (funcall callback nil)))
      t)))
(defconst gneiss-repl--meta-commands
  '(",help" ",status" ",module" ",roots" ",modules" ",inspect" ",doc" ",gc"
    ",test" ",bind" ",release" ",load" ",repair" ",quit" ",shutdown")
  "REPL comma meta-commands offered for completion.")
(defun gneiss-live--completion-table (s module include-roots)
  "Return cached `(LABEL . FIELDS)' completion alist for MODULE in session S."
  (let* ((gen (gneiss-repl--session-generation s))
         (cache (gneiss-repl--session-completion-cache s))
         (key (cons module gen))
         (cached (gethash key cache)))
    (unless cached
      (when (> (hash-table-count cache) 32) (clrhash cache))
      (when-let* ((items (condition-case nil
                             (gneiss-repl-request-sync
                              'completions `((module . ,module) (prefix . "")) s)
                           (error nil))))
        (setq cached (mapcar (lambda (i) (cons (gneiss-repl--field 'label (cdr i)) (cdr i))) items))
        (puthash key cached cache)))
    (when cached
      (let ((seen (make-hash-table :test #'equal))
            (result (copy-sequence cached)))
        (dolist (entry result) (puthash (car entry) t seen))
        (when include-roots
          (dolist (root (condition-case nil
                            (gneiss-repl-request-sync 'list-roots nil s)
                          (error nil)))
            (let ((name (gneiss-repl--field 'name (cdr root))))
              (when (and name (not (gethash name seen)))
                (puthash name t seen)
                (push (cons name `((label ,name) (kind root)
                                   (detail ,(gneiss-repl--field 'ty (cdr root)))))
                      result)))))
        (dolist (kw gneiss-mode--keywords)
          (unless (gethash kw seen)
            (puthash kw t seen)
            (push (cons kw `((label ,kw) (kind keyword))) result)))
        result))))
(defun gneiss-live--completion-kind (kind)
  (pcase kind
    ((or 'function 'prim) 'function)
    ((or 'value 'root) 'variable)
    ('ctor 'constructor)
    ((or 'type 'record) 'struct)
    ((or 'sig 'struct 'functor) 'module)
    ('keyword 'keyword)
    (_ 'text)))
(defun gneiss-live--repl-meta-capf (s limit)
  "Complete REPL `,command' forms after LIMIT when applicable."
  (let ((input (buffer-substring-no-properties limit (point))))
    (when (string-prefix-p "," input)
      (cond
       ((not (string-match-p "[ \t]" input))
        (list limit (point) gneiss-repl--meta-commands :exclusive 'no
              :annotation-function (lambda (_) " [repl]")
              :company-kind (lambda (_) 'keyword)))
       ((string-match "\\`,module[ \t]+\\([^ \t]*\\)\\'" input)
        (let ((start (+ limit (match-beginning 1)))
              (modules (progn
                         (ignore-errors (gneiss-repair--refresh-modules s))
                         (mapcar #'car (gneiss-repl--session-module-list s)))))
          (list start (point) modules :exclusive 'no
                :annotation-function (lambda (_) " [module]")
                :company-kind (lambda (_) 'module))))
       ((string-match "\\`,\\(?:inspect\\|release\\)[ \t]+\\([^ \t]*\\)\\'" input)
        (let* ((start (+ limit (match-beginning 1)))
               (roots (condition-case nil
                          (mapcar (lambda (r) (gneiss-repl--field 'name (cdr r)))
                                  (gneiss-repl-request-sync 'list-roots nil s))
                        (error nil))))
          (list start (point) roots :exclusive 'no
                :annotation-function (lambda (_) " [root]")
                :company-kind (lambda (_) 'variable))))))))
(defun gneiss-live-completion-at-point ()
  "Return typed completions for the possibly qualified prefix at point."
  (let ((s (or gneiss-repl--buffer-session gneiss-repl--session)))
    (when (and s (process-live-p (gneiss-repl--session-process s)))
      (let* ((in-repl (derived-mode-p 'gneiss-repl-mode))
             (limit (if in-repl
                        (marker-position (process-mark (gneiss-repl--session-process s)))
                      (point-min)))
             (ppss (syntax-ppss)))
        (when (and (>= (point) limit) (not (nth 3 ppss)) (not (nth 4 ppss)))
          (or (and in-repl (gneiss-live--repl-meta-capf s limit))
              (let* ((start (max limit (save-excursion (skip-syntax-backward "w_") (point))))
                     (end (save-excursion (skip-syntax-forward "w_") (point)))
                     (module (gneiss-live--module))
                     (table (and module (gneiss-live--completion-table s module in-repl))))
                (when table
                  (let* ((candidates (mapcar #'car table))
                         (buf (current-buffer))
                         (start-marker (copy-marker start))
                         (collection
                          (lambda (string pred action)
                            (if (eq action 'metadata)
                                '(metadata (category . gneiss-symbol))
                              (let* ((prefix
                                      (if (and (buffer-live-p buf)
                                               (eq (current-buffer) buf)
                                               (marker-position start-marker)
                                               (>= (point) (marker-position start-marker)))
                                          (buffer-substring-no-properties
                                           (marker-position start-marker) (point))
                                        string))
                                     (dot (cl-position ?. prefix :from-end t))
                                     (qualifier (and dot (substring prefix 0 (1+ dot))))
                                     (structure-path
                                      (and qualifier
                                           (let ((case-fold-search nil))
                                             (string-match-p "\\(?:\\`\\|\\.\\)[A-Z]" qualifier))))
                                     (filtered
                                      (if qualifier
                                          (cl-remove-if-not
                                           (lambda (c)
                                             (and (string-prefix-p qualifier c)
                                                  (or (not structure-path)
                                                      (not (string-match-p
                                                            "\\." c (length qualifier))))))
                                           candidates)
                                        candidates)))
                                (complete-with-action action filtered string pred))))))
                    (list start end collection
                          :exclusive 'no
                          :annotation-function
                          (lambda (name)
                            (let* ((i (cdr (assoc name table)))
                                   (detail (gneiss-repl--field 'detail i))
                                   (kind (gneiss-repl--field 'kind i)))
                              (if (and detail (not (string-empty-p detail)))
                                  (format " : %s [%s]" detail kind)
                                (format " [%s]" kind))))
                          :company-docsig
                          (lambda (name)
                            (let* ((i (cdr (assoc name table)))
                                   (detail (gneiss-repl--field 'detail i))
                                   (doc (gneiss-repl--field 'doc i)))
                              (concat (or detail "")
                                      (and doc (concat " — " (car (split-string doc "\n")))))))
                          :company-kind
                          (lambda (name)
                            (gneiss-live--completion-kind
                             (gneiss-repl--field 'kind (cdr (assoc name table)))))))))))))))
(defun gneiss-live--xref-backend () 'gneiss-live)
(cl-defmethod xref-backend-identifier-at-point ((_backend (eql gneiss-live)))
  (thing-at-point 'symbol t))
(defun gneiss-live--symbol-info (name)
  (gneiss-repl-request-sync 'describe-symbol `((module . ,(gneiss-live--module)) (name . ,name))))
(defun gneiss-live--xref (name location)
  (let ((path (gneiss-repl--field 'path location)))
    (when path (xref-make name (xref-make-file-location path
                                                        (gneiss-repl--field 'line location) (1- (gneiss-repl--field 'col location)))))))
(cl-defmethod xref-backend-definitions ((_backend (eql gneiss-live)) name)
  (let ((info (gneiss-live--symbol-info name)))
    (delq nil (list (gneiss-live--xref (gneiss-repl--field 'canonical-name info) (gneiss-repl--field 'location info))))))
(cl-defmethod xref-backend-references ((_backend (eql gneiss-live)) name)
  (let* ((info (gneiss-live--symbol-info name))
         (type (gneiss-repl--field 'type-decl info))
         (fields (if type `((type-id . ,(gneiss-repl--field 'type-id type)))
                   `((def . ,(gneiss-repl--field 'canonical-name info))))))
    (delq nil (mapcar (lambda (r) (gneiss-live--xref (gneiss-repl--field 'def (cdr r))
                                                     (gneiss-repl--field 'location (cdr r))))
                      (gneiss-repl-request-sync 'find-references fields)))))

(defun gneiss-repair--source-item-p (item)
  (memq (car-safe item) '(incompatible-caller compile-error)))
(defun gneiss-repair--root-at-point ()
  (let ((item (get-text-property (point) 'gneiss-repair-item)))
    (when (memq (car-safe item) '(live-value-obstacle live-closure-obstacle))
      (gneiss-repl--field 'root (cdr item)))))
(defun gneiss-repair--path-text (path)
  "Format structured retaining PATH as a readable chain."
  (mapconcat
   (lambda (step)
     (let ((name (cdr (assq (car step)
                            '((root . "Root") (vec-index . "VecIndex")
                              (adt-field . "AdtField") (closure-capture . "ClosureCapture")
                              (ctor-arg . "CtorArg") (prim-arg . "PrimArg")
                              (int-map-value . "IntMapValue") (str-map-value . "StrMapValue"))))))
       (format "%s(%s)" (or name (car step))
               (mapconcat (lambda (value)
                            (if (and (stringp value) (memq (car step) '(root str-map-value)))
                                (format "%S" value) (format "%s" value)))
                          (cdr step) ", ")))) path " -> "))
(defun gneiss-repair--location-text (item)
  (let ((loc (gneiss-repl--field 'location (cdr item))))
    (if (gneiss-repl--field 'path loc)
        (format "%s:%s:%s" (gneiss-repl--field 'path loc)
                (gneiss-repl--field 'line loc) (gneiss-repl--field 'col loc))
      "source location unavailable")))
(defun gneiss-repair--insert-location (item)
  (let ((text (gneiss-repair--location-text item)))
    (if (gneiss-repl--field 'path (gneiss-repl--field 'location (cdr item)))
        (insert-text-button text 'face 'link 'follow-link t
                            'action (lambda (_) (gneiss-repair--visit (gneiss-repl--current) item)))
      (insert (propertize text 'face 'shadow)))))

(defun gneiss-repair--insert-diagnostic (item separator)
  "Insert diagnostic ITEM with SEPARATOR between location and summary."
  (let* ((fields (cdr item)) (title (gneiss-repl--field 'title fields)))
    (gneiss-repair--insert-location item)
    (insert separator (propertize (concat (when title (format "[%s] " title))
                                     (gneiss-repl--field 'message fields)) 'face 'error))
    (dolist (note (gneiss-repl--field 'notes fields))
      (insert "\n      ")
      (let ((start (point)))
        (gneiss-repair--insert-location note)
        (insert " — " (gneiss-repl--field 'label (cdr note)))
        (put-text-property start (point) 'gneiss-diagnostic-note note)))
    (when-let* ((hint (gneiss-repl--field 'hint fields)))
      (insert "\n      " (propertize (concat "Hint: " hint) 'face 'shadow)))))

(defun gneiss-repair--insert-item (item)
  (let ((start (point)) (fields (cdr item)))
    (insert "  [ ] ")
    (pcase (car item)
      ('incompatible-caller
       (insert (propertize (gneiss-repl--field 'def fields) 'face 'font-lock-function-name-face) "  ")
       (gneiss-repair--insert-location item)
       (insert "\n      " (propertize (gneiss-repl--field 'changed-target fields)
                                    'face 'font-lock-function-name-face) ": "
               (propertize (format "%s  ->  %s"
                                   (or (gneiss-repl--field 'expected-ty fields) "unknown")
                                   (or (gneiss-repl--field 'actual-ty fields) "removed"))
                           'face 'font-lock-type-face)))
      ('compile-error
       (gneiss-repair--insert-diagnostic item "\n      "))
      (_ (insert (format "root %S  " (gneiss-repl--field 'root fields))
                 (if (eq (car item) 'live-value-obstacle)
                     (concat "changed type " (propertize (gneiss-repl--field 'type-name fields)
                                                         'face 'font-lock-type-face))
                   (gneiss-repl--field 'reason fields))
                 "  (" (gneiss-repair--path-text (gneiss-repl--field 'path fields)) ")")))
    (insert "\n")
    (add-text-properties start (point)
                         (list 'gneiss-repair-item item 'mouse-face 'highlight
                               'help-echo "RET or mouse-1: visit repair item"))))

(defun gneiss-errors--display (s conditions &optional title)
  (with-current-buffer (get-buffer-create "*gneiss-errors*")
    (gneiss-errors-mode)
    (setq gneiss-repl--buffer-session s)
    (let ((inhibit-read-only t))
      (erase-buffer)
      (insert (propertize (or title "Gneiss compile errors") 'face 'bold)
              (propertize "     RET visit source   q close\n\n" 'face 'shadow))
      (dolist (item conditions)
        (let ((start (point)))
          (gneiss-repair--insert-diagnostic item "  ")
          (insert "\n")
          (put-text-property start (point) 'gneiss-repair-item item)))
      (goto-char (point-min))
      (forward-line 2)
      (set-buffer-modified-p nil))
    (display-buffer (current-buffer))))

(defun gneiss-repair--pending-line ()
  (when-let* ((s gneiss-repl--buffer-session)
              (buffers (gneiss-repair--open-buffers s)))
    (propertize (concat " Modified buffers ready to sync on g/c: "
                        (mapconcat #'buffer-name buffers ", ")) 'face 'warning)))

(defun gneiss-repl--repair-buffer (s fields &optional notice)
  (let ((conds (gneiss-repl--field 'conditions fields)))
    (gneiss-repair--remember-sources s conds)
    (setf (gneiss-repl--session-conditions s) conds
          (gneiss-repl--session-repair-index s) nil)
    (with-current-buffer (get-buffer-create "*gneiss-repair*")
      (unless (derived-mode-p 'gneiss-repair-mode) (gneiss-repair-mode))
      (setq gneiss-repl--buffer-session s)
      (let ((old-point (point)) (inhibit-read-only t))
        (erase-buffer)
        (insert (propertize (format "Gneiss repair candidate #%s (base gen %s)"
                                    (gneiss-repl--session-candidate s)
                                    (gneiss-repl--session-base-gen s)) 'face 'bold)
                " — " (if conds (propertize (format "%d item%s remaining" (length conds)
                                                    (if (cdr conds) "s" "")) 'face 'warning)
                        (propertize "READY TO COMMIT (0 items remaining)" 'face 'success)) "\n")
        (when notice (insert (propertize notice 'face 'warning) "\n"))
        (insert (if conds "Visit items with RET, edit your .gneiss files, then press g to recheck or c to commit."
                  "All conditions resolved — press c to commit atomically.") "\n\n")
        (dolist (section '(("Callers & Compile Errors" incompatible-caller compile-error)
                           ("Live Roots" live-value-obstacle live-closure-obstacle)))
          (let ((items (cl-remove-if-not (lambda (item) (memq (car item) (cdr section))) conds)))
            (when items
              (insert (propertize (car section) 'face 'bold) "\n")
              (mapc #'gneiss-repair--insert-item items)
              (insert "\n"))))
        (insert (propertize (concat "n/p move   RET visit   r replace root   m migrate root   x release root   q quit\n"
                                    "g recheck   R reload buffers   c commit   b rebase   s shelve   k discard\n")
                            'face 'shadow))
        (goto-char (min old-point (point-max)))
        (unless (get-text-property (point) 'gneiss-repair-item)
          (when-let* ((first (next-single-property-change (point-min) 'gneiss-repair-item)))
            (goto-char first)))
        (set-buffer-modified-p nil))))
  (force-mode-line-update t)
  (pop-to-buffer "*gneiss-repair*"))
(defun gneiss-repair-next-item (&optional backward)
  "Move to the next checklist item, or previous if BACKWARD."
  (interactive)
  (let ((positions nil) (pos (point-min))
        (item-start (if (get-text-property (point) 'gneiss-repair-item)
                        (or (previous-single-property-change (1+ (point)) 'gneiss-repair-item)
                            (point-min))
                      (point))))
    (while (< pos (point-max))
      (when (get-text-property pos 'gneiss-repair-item) (push pos positions))
      (setq pos (next-single-property-change pos 'gneiss-repair-item nil (point-max))))
    (setq positions (nreverse positions))
    (let ((target (if backward
                      (or (car (last (cl-remove-if-not (lambda (p) (< p item-start)) positions)))
                          (car (last positions)))
                    (or (cl-find-if (lambda (p) (> p (point))) positions) (car positions)))))
      (when target (goto-char target)))))
(defun gneiss-repair-previous-item ()
  "Move to the previous checklist item."
  (interactive) (gneiss-repair-next-item t))
(defun gneiss-repair--byte-position (offset)
  "Return buffer position of zero-based UTF-8 byte OFFSET."
  (let ((bytes (encode-coding-string (buffer-substring-no-properties (point-min) (point-max)) 'utf-8)))
    (+ (point-min) (length (decode-coding-string (substring bytes 0 (min offset (length bytes))) 'utf-8)))))
(defun gneiss-repair--visit (s item)
  (if (not (or (gneiss-repair--source-item-p item) (eq (car item) 'note)))
      (message "Press r to replace root %S or x to release it" (gneiss-repl--field 'root (cdr item)))
    (let* ((fields (cdr item)) (loc (gneiss-repl--field 'location fields))
           (path (gneiss-repl--field 'path loc))
           (canonical (gneiss-repl--field 'def fields))
           (module (or (and canonical (string-match "\\`\\(.+\\)\\.[^.]+\\'" canonical)
                            (match-string 1 canonical))
                       (and path (string-remove-suffix ".gneiss" path))))
           (absolute (and path (expand-file-name path (gneiss-repl--session-root s))))
           (buffer (or (and absolute (get-file-buffer absolute))
                       (and (not (and absolute (file-exists-p absolute)))
                            (cl-find-if (lambda (b) (with-current-buffer b
                                                     (and (derived-mode-p 'gneiss-mode) module
                                                          (equal module (gneiss-live--module))))) (buffer-list))))))
      (unless (or buffer (and absolute (file-exists-p absolute)))
        (user-error "No source file available for this repair item"))
      (if buffer (pop-to-buffer buffer '(display-buffer-pop-up-window))
        (find-file-other-window absolute))
      (setq gneiss-repl--buffer-session s)
      (save-restriction
        (widen)
        (let* ((span (or (gneiss-repl--field 'span loc) (gneiss-repl--field 'span fields)))
               (start (gneiss-repl--field 'start span)) (end (gneiss-repl--field 'end span)))
          (goto-char (point-min))
          (if (gneiss-repl--field 'line loc)
              (progn (forward-line (1- (gneiss-repl--field 'line loc)))
                     (forward-char (min (1- (or (gneiss-repl--field 'col loc) 1))
                                        (- (line-end-position) (point)))))
            (when start (goto-char (gneiss-repair--byte-position start))))
          (pulse-momentary-highlight-region
           (point) (if (and start end (> end start))
                       (max (point) (gneiss-repair--byte-position end))
                     (line-end-position))))))))
(defun gneiss-repair-visit-item ()
  "Visit the checklist item at point in its real source file."
  (interactive)
  (let ((item (or (get-text-property (point) 'gneiss-diagnostic-note)
                  (get-text-property (point) 'gneiss-repair-item))))
    (unless item (user-error "No repair item at point"))
    (gneiss-repair--visit (gneiss-repl--current) item)))
(defun gneiss-repair-mouse-visit (event)
  "Visit the repair item clicked by EVENT."
  (interactive "e") (mouse-set-point event) (gneiss-repair-visit-item))
(defun gneiss-live-repair-next ()
  "Visit the first or next remaining source repair item."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (items (cl-remove-if-not #'gneiss-repair--source-item-p (gneiss-repl--session-conditions s))))
    (unless items (user-error "No source repair items remaining"))
    (let ((index (mod (1+ (or (gneiss-repl--session-repair-index s) -1)) (length items))))
      (setf (gneiss-repl--session-repair-index s) index)
      (gneiss-repair--visit s (nth index items)))))
(defun gneiss-repair--refresh-modules (s)
  "Cache the names and source paths published in S's current generation."
  (unless (equal (gneiss-repl--session-module-list-generation s)
                 (gneiss-repl--session-generation s))
    (let ((modules (gneiss-repl-request-sync 'list-modules nil s)))
      (setf (gneiss-repl--session-module-list s)
            (mapcar (lambda (module)
                      (cons (gneiss-repl--field 'name (cdr module))
                            (gneiss-repl--field 'path (cdr module))))
                    modules)
            (gneiss-repl--session-module-list-generation s)
            (gneiss-repl--session-generation s)))))

(defun gneiss-repair--record-source (s module &optional path)
  "Associate MODULE and/or PATH with S's currently open repair candidate."
  (when-let* ((id (gneiss-repl--session-candidate s)))
    (let ((sources (and (equal id (gneiss-repl--session-repair-sources-candidate s))
                        (gneiss-repl--session-repair-sources s))))
      (when path (cl-pushnew (cons path path) sources :test #'equal))
      (when module (cl-pushnew (cons module path) sources :test #'equal))
      (setf (gneiss-repl--session-repair-sources-candidate s) id
            (gneiss-repl--session-repair-sources s) sources))))

(defun gneiss-repair--remember-sources (s conditions)
  "Remember source keys from CONDITIONS while S's candidate remains open.
A broken startup module may lose its last condition before it is published."
  (let* ((id (gneiss-repl--session-candidate s))
         (sources (and (equal id (gneiss-repl--session-repair-sources-candidate s))
                       (gneiss-repl--session-repair-sources s))))
    (dolist (condition conditions)
      (let* ((fields (cdr condition))
             (path (gneiss-repl--field 'path (gneiss-repl--field 'location fields))))
        (when path (cl-pushnew (cons path path) sources :test #'equal))
        (dolist (field '(def changed-target type-name))
          (when-let* ((name (gneiss-repl--field field fields))
                      ((string-match "\\`\\(.+\\)\\.[^.]+\\'" name)))
            (cl-pushnew (cons (match-string 1 name) nil) sources :test #'equal)))))
    (setf (gneiss-repl--session-repair-sources-candidate s) id
          (gneiss-repl--session-repair-sources s) sources)))

(defun gneiss-repair--buffer-key (root sources)
  "Return this project buffer's wire source key in ROOT, using SOURCES."
  (when (and root sources (derived-mode-p 'gneiss-mode))
    (save-restriction
      (widen)
      (or (and buffer-file-name
               (cl-loop for (_ . path) in sources
                        when (and path (equal (file-truename (expand-file-name path root))
                                              (file-truename buffer-file-name)))
                        return path))
          (when-let* (((file-in-directory-p (or buffer-file-name default-directory) root))
                      (module (gneiss-live--module t)))
            (car (assoc module sources)))))))

(defun gneiss-repair--candidate-sources (s)
  "Return source entries belonging to S's open repair candidate."
  (let ((modules (gneiss-repl--session-module-list s)))
    (mapcar (lambda (entry)
              (if (cdr entry)
                  entry
                (or (assoc (car entry) modules) entry)))
            (gneiss-repl--session-repair-sources s))))

(defun gneiss-repair--candidate-module-names (s)
  "Return module names known to belong to S's open repair candidate."
  (let ((root (gneiss-repl--session-root s))
        (modules (gneiss-repl--session-module-list s))
        names)
    (dolist (entry (gneiss-repair--candidate-sources s))
      (let ((key (car entry))
            (path (cdr entry)))
        (when (and key (not (string-match-p "[/\\]" key)))
          (cl-pushnew key names :test #'equal))
        (when path
          (let ((tru (file-truename (expand-file-name path root))))
            (dolist (m modules)
              (when (and (cdr m)
                         (equal (file-truename (expand-file-name (cdr m) root)) tru))
                (cl-pushnew (car m) names :test #'equal)))))))
    names))

(defun gneiss-repair--buffer-imports ()
  "Return module names imported by the current Gneiss buffer."
  (when (derived-mode-p 'gneiss-mode)
    (save-excursion
      (save-restriction
        (widen)
        (goto-char (point-min))
        (let (imports)
          (while (re-search-forward
                  "([ \t\n]*import[ \t\n]+\\([a-z][a-zA-Z0-9_.?!'-]*\\)" nil t)
            (let ((start (match-beginning 0))
                  (name (match-string-no-properties 1)))
              (unless (save-excursion (nth 4 (syntax-ppss start)))
                (cl-pushnew name imports :test #'equal))))
          imports)))))

(defun gneiss-repair--buffer-depends-on-p (target-modules)
  "Return non-nil when the current buffer imports any module in TARGET-MODULES."
  (and target-modules
       (cl-some (lambda (imp) (member imp target-modules))
                (gneiss-repair--buffer-imports))))

(defun gneiss-repair--candidate-imports (s cand-sources)
  "Return module names imported by open buffers belonging to CAND-SOURCES."
  (when cand-sources
    (let ((root (gneiss-repl--session-root s))
          (id (gneiss-repl--session-candidate s))
          imports)
      (dolist (buffer (buffer-list))
        (with-current-buffer buffer
          (when (and (derived-mode-p 'gneiss-mode)
                     (or (and (eq gneiss-repl--staged-session s)
                              (equal (car gneiss-repl--staged-sync) id))
                         (gneiss-repair--buffer-key root cand-sources)))
            (dolist (imp (gneiss-repair--buffer-imports))
              (cl-pushnew imp imports :test #'equal)))))
      imports)))

(defun gneiss-repair--buffer-related-p (s cand-sources cand-modules cand-imports)
  "Return non-nil when the current buffer is related to S's repair candidate."
  (let ((id (gneiss-repl--session-candidate s)))
    (or (null cand-sources)
        (and (eq gneiss-repl--staged-session s)
             (equal (car gneiss-repl--staged-sync) id))
        (and (gneiss-repair--buffer-key (gneiss-repl--session-root s) cand-sources) t)
        (and cand-imports (member (gneiss-live--module t) cand-imports) t)
        (gneiss-repair--buffer-depends-on-p cand-modules))))

(defun gneiss-repair--buffer-in-candidate-p (s)
  "Return non-nil when the current buffer belongs to S's open repair candidate."
  (when (gneiss-repl--session-candidate s)
    (let* ((cand-sources (gneiss-repair--candidate-sources s))
           (cand-modules (gneiss-repair--candidate-module-names s))
           (cand-imports (gneiss-repair--candidate-imports s cand-sources)))
      (gneiss-repair--buffer-related-p s cand-sources cand-modules cand-imports))))

(defun gneiss-repair--open-sources (s force)
  "Find (BUFFER . KEY) pairs with edits for S, or all matches when FORCE."
  (let* ((root (gneiss-repl--session-root s))
         (cand-sources (gneiss-repair--candidate-sources s))
         (cand-modules (gneiss-repair--candidate-module-names s))
         (cand-imports (gneiss-repair--candidate-imports s cand-sources))
         (all-sources (append cand-sources (gneiss-repl--session-module-list s))))
    (cl-loop for buffer in (buffer-list)
             for key = (with-current-buffer buffer
                         (when (or force
                                   (let ((tick (if (and (eq gneiss-repl--staged-session s)
							(or (eq (car gneiss-repl--staged-sync) 'published)
							    (and (gneiss-repl--session-candidate s)
								 (equal (car gneiss-repl--staged-sync)
									(gneiss-repl--session-candidate s)))))
                                                   (cdr gneiss-repl--staged-sync)
                                                 gneiss-repl--last-synced-tick)))
                                     (if tick (/= tick (buffer-chars-modified-tick))
                                       (buffer-modified-p))))
                           (when (or force
                                     (gneiss-repair--buffer-related-p
                                      s cand-sources cand-modules cand-imports))
                             (gneiss-repair--buffer-key root all-sources))))
             when key collect (cons buffer key))))

(defun gneiss-repair--open-buffers (s)
  "Return project buffers with source edits awaiting sync into S."
  (mapcar #'car (gneiss-repair--open-sources s nil)))

(defun gneiss-repair--sync-open-buffers (s &optional force)
  "Stage edited project buffers in S's open candidate, or all when FORCE.
Return non-nil when the server supplied an updated checklist."
  (when-let* ((id (gneiss-repl--session-candidate s)))
    (gneiss-repair--refresh-modules s)
    (let (edits ticks)
      (dolist (entry (gneiss-repair--open-sources s force))
        (with-current-buffer (car entry)
          (save-restriction
            (widen)
            (push (list (cdr entry) (buffer-substring-no-properties (point-min) (point-max))) edits)
            (push (cons (current-buffer) (buffer-chars-modified-tick)) ticks))))
      (when edits
        (gneiss-repl-request-sync 'repair-edit
                                  `((candidate . ,id)
                                    (expected-gen . ,(gneiss-repl--session-base-gen s))
                                    (edits . ,edits)) s)
        (dolist (entry ticks)
          (when (buffer-live-p (car entry))
            (with-current-buffer (car entry)
              (setq gneiss-repl--staged-session s
                    gneiss-repl--staged-sync (cons id (cdr entry))))))
        t))))

(gneiss-repl--defcommand gneiss-repair-recheck (&optional force)
  "Stage edited buffers and refresh the repair checklist; FORCE reloads all."
  (interactive)
  (if (gneiss-repair--sync-open-buffers (gneiss-repl--current) force)
      (pop-to-buffer "*gneiss-repair*")
    (gneiss-live-show-repair)))

(gneiss-repl--defcommand gneiss-repair-reload-buffers ()
  "Replace staged sources with the contents of all matching open buffers."
  (interactive)
  (gneiss-repair-recheck t))

(gneiss-repl--defcommand gneiss-live-show-repair ()
  "Refresh and display the active repair candidate."
  (interactive)
  (let* ((s (gneiss-repl--current)) (id (gneiss-repl--session-candidate s)))
    (unless id (user-error "No active repair candidate"))
    (gneiss-repair--refresh-modules s)
    (let ((fields (gneiss-repl-request-sync 'candidate-status `((candidate . ,id)))))
      (setf (gneiss-repl--session-base-gen s) (gneiss-repl--field 'base-gen fields))
      (gneiss-repl--repair-buffer s fields))
    (pop-to-buffer "*gneiss-repair*")))

(defun gneiss-repair--request (op &optional fields)
  (let* ((s (gneiss-repl--current)) (id (gneiss-repl--session-candidate s)))
    (unless id (user-error "No active repair candidate"))
    (let ((result
           (gneiss-repl-request-sync
            op
            (append `((candidate . ,id))
                    (unless (eq op 'repair-rebase) `((expected-gen . ,(gneiss-repl--session-base-gen s))))
                    fields)
            s)))
      (message "%s" (gneiss-repl--publish-text result))
      result)))
(gneiss-repl--defcommand gneiss-repair-define-form (&optional module source)
  "Stage SOURCE in MODULE, or visit the next caller needing repair."
  (interactive)
  (cond ((and module source)
         (gneiss-repair--request 'repair-define-form `((module . ,module) (source . ,source))))
        ((derived-mode-p 'gneiss-mode) (gneiss-live-repair-define-form))
        (t (gneiss-live-repair-next))))

(defvar gneiss-live-mode-map)
(defvar-local gneiss-repair--replacement nil
  "The draft's original (SESSION ROOT MODULE CANDIDATE MIGRATE) context.")
(defconst gneiss-repair--extract-heading "; --- extract (active generation) ---")
(defconst gneiss-repair--construct-heading "; --- construct (new generation; bound as: old) ---")

(defun gneiss-repair--migration-parts ()
  "Return the extract and construction sources from the migration buffer."
  (save-excursion
    (goto-char (point-min))
    (cl-flet ((find-heading (heading)
                (unless (re-search-forward (concat "^" (regexp-quote heading) "$") nil t)
                  (user-error "Missing migration section %s" heading))
                (prog1 (line-beginning-position) (forward-line 1))))
      (find-heading gneiss-repair--extract-heading)
      (let* ((start (point)) (end (find-heading gneiss-repair--construct-heading)))
        (cons (string-trim (buffer-substring-no-properties start end))
              (string-trim (buffer-substring-no-properties (point) (point-max))))))))

(defun gneiss-repair--replacement-context ()
  "Ensure this draft belongs to the open candidate and return its context."
  (let ((session (gneiss-repl--current)))
    (unless (and (eq (car gneiss-repair--replacement) session)
                 (equal (nth 3 gneiss-repair--replacement) (gneiss-repl--session-candidate session)))
      (user-error "This replacement belongs to a different repair candidate"))
    (cdr gneiss-repair--replacement)))

(gneiss-repl--defcommand gneiss-repair--preview-extract ()
  "Evaluate the extract section in the active generation."
  (interactive)
  (let ((module (nth 1 (gneiss-repair--replacement-context))))
    (gneiss-live--eval-expression (car (gneiss-repair--migration-parts)) module)))

(gneiss-repl--defcommand gneiss-repair--stage-replacement ()
  "Stage the replacement expression or two-step migration from this buffer."
  (interactive)
  (pcase-let* ((`(,root ,module ,_ ,migrate) (gneiss-repair--replacement-context))
               (draft (current-buffer))
               (parts (and migrate (gneiss-repair--migration-parts)))
               (expr (if migrate (cdr parts) (buffer-substring-no-properties (point-min) (point-max)))))
    (gneiss-repair--request 'repair-replace-root
                            (append `((root . ,root) (module . ,module) (expr . ,expr))
                                    (and migrate `((extract . ,(car parts)) (bind . "old")))))
    (kill-buffer draft)))

(defun gneiss-repair--cancel-replacement ()
  "Cancel the root replacement buffer."
  (interactive) (set-buffer-modified-p nil) (kill-buffer (current-buffer)))

(defun gneiss-repair--insert-root-draft (root info migrate)
  "Insert comments describing ROOT from inspection INFO and sections for MIGRATE."
  (cl-flet ((comment (text)
              (dolist (line (split-string text "\n")) (insert "; " line "\n"))))
    (comment (format "%s root %S: %s : %s" (if migrate "Migrate" "Replace") root
                     (gneiss-repl--field 'summary info) (gneiss-repl--field 'ty info)))
    (cl-loop for field in (gneiss-repl--field 'fields info) for index from 1
             do (comment (format "Field %d (%s): %s" index
                                 (gneiss-repl--field 'kind field)
                                 (gneiss-repl--field 'summary field)))))
  (if migrate
      (progn
        (insert "; C-c C-p previews the extract.  C-c C-c stages both expressions.  C-c C-k cancels.\n\n"
                gneiss-repair--extract-heading "\n")
        (save-excursion (insert "\n" gneiss-repair--construct-heading "\n\n")))
    (insert "; C-c C-c to stage replacement expression; C-c C-k to cancel.\n\n")))

(defun gneiss-repair--edit-root (root module migrate)
  "Open the replacement editor for ROOT in MODULE, with two sections for MIGRATE."
  (let* ((s (gneiss-repl--current))
         (candidate (or (gneiss-repl--session-candidate s) (user-error "No active repair candidate")))
         (root (or root (gneiss-repair--root-at-point) (gneiss-repl--read-root)))
         (module (or module (gneiss-repl--session-module s)))
         (context (list root module candidate migrate))
         (name (format "*gneiss-%s-root: %s*" (if migrate "migrate" "replace") root))
         (buffer (get-buffer name))
         (previous (and buffer (buffer-local-value 'gneiss-repair--replacement buffer))))
    (unless (and (eq (car previous) s) (equal (cdr previous) context))
      (let ((info (gneiss-repl-request-sync 'inspect-root `((root . ,root)) s)))
        (when buffer
          (with-current-buffer buffer (rename-buffer (concat name " (previous draft)") t)))
        (setq buffer (get-buffer-create name))
        (with-current-buffer buffer
          (gneiss-mode)
          (gneiss-repair--insert-root-draft root info migrate)
          (setq gneiss-repl--buffer-session s
                gneiss-repair--replacement (cons s context))
          (let ((map (copy-keymap gneiss-live-mode-map)))
            (define-key map (kbd "C-c C-c") #'gneiss-repair--stage-replacement)
            (define-key map (kbd "C-c C-k") #'gneiss-repair--cancel-replacement)
            (when migrate (define-key map (kbd "C-c C-p") #'gneiss-repair--preview-extract))
            (setq-local minor-mode-overriding-map-alist `((gneiss-live-mode . ,map))))
          (gneiss-live-mode 1))))
    (pop-to-buffer buffer)))

(gneiss-repl--defcommand gneiss-repair-replace-root (&optional root expr module)
  "Stage EXPR for ROOT, or open a source buffer for its replacement."
  (interactive)
  (if expr
      (gneiss-repair--request 'repair-replace-root
                              `((root . ,(or root (gneiss-repair--root-at-point) (gneiss-repl--read-root)))
                                (expr . ,expr) (module . ,(or module (gneiss-repl--session-module
                                                                    (gneiss-repl--current))))))
    (gneiss-repair--edit-root root module nil)))

(gneiss-repl--defcommand gneiss-repair-migrate-root (&optional root module)
  "Edit the extract and construction expressions for ROOT in MODULE."
  (interactive)
  (gneiss-repair--edit-root root module t))

(gneiss-repl--defcommand gneiss-repair-release-root (&optional root)
  "Stage release of ROOT, defaulting to the root at point."
  (interactive)
  (gneiss-repair--request 'repair-release-root
                          `((root . ,(or root (gneiss-repair--root-at-point) (gneiss-repl--read-root))))))

(gneiss-repl--defcommand gneiss-repair-retry (&optional interactive)
  "Sync edited buffers and atomically commit the repaired candidate."
  (interactive (list t))
  (let ((s (gneiss-repl--current)))
    (gneiss-repair--sync-open-buffers s)
    (condition-case err
        (gneiss-repair--request 'repair-retry)
      (gneiss-repl-error
       (unless (eq (cadr err) 'conditions-remain) (signal (car err) (cdr err)))
       (let* ((fields (nthcdr 3 err))
              (count (length (gneiss-repl--field 'conditions fields)))
              (notice (format "Cannot commit yet — %d condition%s remain%s"
                              count (if (= count 1) "" "s") (if (= count 1) "s" ""))))
         (gneiss-repl--repair-buffer s fields notice)
         (unless interactive (signal (car err) (cdr err)))
         (message "%s" notice)
         'conditions-remain)))))

(defun gneiss-repair-quit ()
  "Bury the repair checklist, preserving the open candidate."
  (interactive)
  (let ((id (and gneiss-repl--buffer-session
                 (gneiss-repl--session-candidate gneiss-repl--buffer-session))))
    (quit-window)
    (when id
      (message "Repair candidate #%s is still open — C-c C-p C-p to reopen, C-c C-p c to commit, C-c C-p k to discard." id))))
(gneiss-repl--defcommand gneiss-repair-rebase ()
  "Rebase the open candidate or resume the most recently shelved one."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (id (or (gneiss-repl--session-candidate s) (car (gneiss-repl--session-shelved-candidates s)))))
    (unless id (user-error "No open or shelved repair candidate"))
    (gneiss-repl-request-sync 'repair-rebase `((candidate . ,id)) s)))

(gneiss-repl--defcommand gneiss-repair-shelve () "Shelve the candidate." (interactive) (gneiss-repair--request 'repair-shelve))

(gneiss-repl--defcommand gneiss-repair-discard () "Discard the candidate." (interactive) (gneiss-repair--request 'repair-discard))

(defvar gneiss-repair-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("n" . gneiss-repair-next-item) ("p" . gneiss-repair-previous-item)
                       ("RET" . gneiss-repair-visit-item) ("<mouse-1>" . gneiss-repair-mouse-visit)
                       ("q" . gneiss-repair-quit) ("d" . gneiss-repair-define-form) ("r" . gneiss-repair-replace-root)
                       ("m" . gneiss-repair-migrate-root) ("x" . gneiss-repair-release-root)
                       ("c" . gneiss-repair-retry) ("b" . gneiss-repair-rebase)
                       ("s" . gneiss-repair-shelve) ("k" . gneiss-repair-discard)
                       ("g" . gneiss-repair-recheck) ("R" . gneiss-repair-reload-buffers)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
(define-derived-mode gneiss-repair-mode special-mode "Gneiss-Repair"
  "Repair an incompatible live edit."
  (setq-local header-line-format '(:eval (gneiss-repair--pending-line))))
(defvar gneiss-errors-mode-map
  (let ((map (make-sparse-keymap)))
    (define-key map (kbd "RET") #'gneiss-repair-visit-item)
    map))
(define-derived-mode gneiss-errors-mode special-mode "Gneiss-Errors"
  "Visit diagnostics from a failed source publication.")
(defvar gneiss-live-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("C-c C-c" . gneiss-live-define-form) ("C-c C-r" . gneiss-live-eval-region)
                       ("C-c C-k" . gneiss-live-load-module)
                       ("C-c C-t" . gneiss-repl-run-tests)
                       ("C-c C-e" . gneiss-live-eval-last-sexp) ("C-x C-e" . gneiss-live-eval-last-sexp)
                       ("C-c C-z" . gneiss-live-switch-to-repl) ("C-c C-d d" . gneiss-live-describe-symbol)
                       ("C-c C-d t" . gneiss-live-type-at-point) ("C-c C-i" . gneiss-live-inspect-root)
                       ("C-c C-p C-p" . gneiss-live-show-repair) ("C-c C-p d" . gneiss-live-repair-define-form)
                       ("C-c C-p n" . gneiss-live-repair-next) ("C-c C-p c" . gneiss-repair-retry) ("C-c C-p b" . gneiss-repair-rebase)
                       ("C-c C-p s" . gneiss-repair-shelve) ("C-c C-p k" . gneiss-repair-discard)
                       ("C-c C-g" . gneiss-live-gc-revisions)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
(defun gneiss-live--lighter ()
  (let* ((s (or gneiss-repl--buffer-session gneiss-repl--session))
         (id (and s (gneiss-repl--session-candidate s)))
         (count (and id (length (gneiss-repl--session-conditions s)))))
    (if id (format " Gneiss-Live[Repair #%s: %s]" id
                   (if (= count 0) "READY" (format "%s left" count)))
      " Gneiss-Live")))
(defun gneiss-live--source-changed (&rest _ignored)
  "Remember edits even when subsequently saved before the first full sync."
  (unless gneiss-repl--last-synced-tick
    (setq gneiss-repl--last-synced-tick 0)))
;;;###autoload
(define-minor-mode gneiss-live-mode
  "Use the live server for editing, documentation and navigation."
  :lighter (:eval (gneiss-live--lighter)) :keymap gneiss-live-mode-map
  (if gneiss-live-mode
      (progn
        (let ((s (gneiss-repl--current)))
          (unless (eq gneiss-repl--buffer-session s)
            ;; Attachment alone does not prove that the server has this source.
            (setq gneiss-repl--last-synced-tick (and (buffer-modified-p) 0)
                  gneiss-repl--staged-sync nil))
          (setq gneiss-repl--buffer-session s))
        (add-hook 'after-change-functions #'gneiss-live--source-changed nil t)
        (add-hook 'eldoc-documentation-functions #'gneiss-live-eldoc-function nil t)
        (add-hook 'completion-at-point-functions #'gneiss-live-completion-at-point nil t)
        (add-hook 'xref-backend-functions #'gneiss-live--xref-backend nil t))
    (remove-hook 'after-change-functions #'gneiss-live--source-changed t)
    (remove-hook 'eldoc-documentation-functions #'gneiss-live-eldoc-function t)
    (remove-hook 'completion-at-point-functions #'gneiss-live-completion-at-point t)
    (remove-hook 'xref-backend-functions #'gneiss-live--xref-backend t)))
(defun gneiss-repl--maybe-enable ()
  (when (and (derived-mode-p 'gneiss-mode) gneiss-repl--session
             (process-live-p (gneiss-repl--session-process gneiss-repl--session))
             (equal (file-name-as-directory
                     (file-truename (gneiss-mode--project-root buffer-file-name)))
                    (file-name-as-directory
                     (file-truename (gneiss-repl--session-root gneiss-repl--session)))))
    (gneiss-live-mode 1)))
(add-hook 'gneiss-mode-hook #'gneiss-repl--maybe-enable)
(provide 'gneiss-repl)
;;; gneiss-repl.el ends here
