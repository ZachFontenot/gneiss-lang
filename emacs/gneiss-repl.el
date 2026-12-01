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
(require 'gneiss-mode)

(defcustom gneiss-repl-request-timeout 10
  "Maximum seconds to wait for a synchronous server response."
  :type 'number :group 'gneiss)
(cl-defstruct (gneiss-repl--session (:constructor gneiss-repl--make-session))
  process root (module "user") (generation 0) candidate base-gen
  owned (next-id 0) (pending (make-hash-table :test #'eql)) (input ""))
(defvar gneiss-repl--session nil)
(defvar gneiss-repl--sending-input nil)
(defvar-local gneiss-repl--buffer-session nil)
(define-error 'gneiss-repl-error "Gneiss server error")

(defun gneiss-repl--field (key fields)
  "Get KEY from wire FIELDS."
  (cadr (assq key fields)))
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
(defun gneiss-repl--current ()
  (let ((s (or gneiss-repl--buffer-session gneiss-repl--session)))
    (unless (and s (process-live-p (gneiss-repl--session-process s)))
      (user-error "No live Gneiss connection; use M-x gneiss-jack-in"))
    s))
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
            (let* ((response (read line)) (id (nth 1 response))
                   (callback (gethash id (gneiss-repl--session-pending s))))
              (when callback
                (remhash id (gneiss-repl--session-pending s))
                (funcall callback (nth 2 response))))
          (error (message "Gneiss response: %s" (error-message-string err))))))))
(defun gneiss-repl--sentinel (process event)
  (unless (process-live-p process)
    (let ((s (process-get process 'gneiss-session)))
      (when s
        (let (callbacks)
          (maphash (lambda (_ cb) (push cb callbacks)) (gneiss-repl--session-pending s))
          (clrhash (gneiss-repl--session-pending s))
          (dolist (cb callbacks) (funcall cb `(err disconnected ,(string-trim event)))))
        (dolist (buffer (buffer-list))
          (with-current-buffer buffer
            (when (eq gneiss-repl--buffer-session s)
              (when (bound-and-true-p gneiss-live-mode) (gneiss-live-mode -1))
              (setq gneiss-repl--buffer-session nil))))))))
(defun gneiss-repl-request (op fields callback &optional session)
  "Send OP with alist FIELDS; invoke CALLBACK with (ok PAYLOAD) or (err ...)."
  (let* ((s (or session (gneiss-repl--current)))
         (id (cl-incf (gneiss-repl--session-next-id s))))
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
         (deadline (+ (float-time) gneiss-repl-request-timeout))
         (id (gneiss-repl-request op fields
                                  (lambda (r) (setq response r done t)) s)))
    (unwind-protect
        (progn
          (while (and (not done) (< (float-time) deadline))
            (accept-process-output (gneiss-repl--session-process s) 0.05))
          (unless done (signal 'gneiss-repl-error '(timeout "Request timed out")))
          (if (eq (car response) 'ok)
              (cadr response)
            (when (eq (cadr response) 'conditions-remain)
              (gneiss-live-show-repair))
            (signal 'gneiss-repl-error (cdr response))))
      (remhash id (gneiss-repl--session-pending s)))))
(defun gneiss-repl--observe (s payload)
  (let* ((tag (car-safe payload))
         (fields (if (symbolp tag) (cdr payload) payload))
         (gen (gneiss-repl--field 'gen fields)))
    (when gen (setf (gneiss-repl--session-generation s) gen))
    (when (memq tag '(needs-repair updated rebased))
      (setf (gneiss-repl--session-candidate s) (gneiss-repl--field 'candidate fields)
            (gneiss-repl--session-base-gen s) (gneiss-repl--field 'base-gen fields))
      (gneiss-repl--repair-buffer s (cons '(status open) fields)))
    (when (memq tag '(committed discarded shelved))
      (gneiss-repl--repair-buffer s
                                  `((status ,tag)
                                    (candidate ,(gneiss-repl--session-candidate s))
                                    (base-gen ,(gneiss-repl--session-base-gen s))
                                    ,@fields))
      (unless (eq tag 'shelved)
        (setf (gneiss-repl--session-candidate s) nil)))
    (when (and gen (not gneiss-repl--sending-input))
      (gneiss-repl--refresh-prompt s))))
(defun gneiss-repl--command ()
  "Return command list for the configured Gneiss executable."
  (list (gneiss-mode--resolve-executable)))
(defun gneiss-live--module ()
  "Return the current buffer's module name, or the REPL scope."
  (save-excursion
    (goto-char (point-min))
    (if (re-search-forward "^[ \t]*(module[ \t\n]+\\([^ \t\n()]+\\)" nil t)
        (match-string-no-properties 1)
      (if gneiss-repl--session (gneiss-repl--session-module gneiss-repl--session) "user"))))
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
      (progn (gneiss-repl-request-sync 'status nil s)
             (dolist (b (buffer-list))
               (with-current-buffer b (gneiss-repl--maybe-enable)))
             (pop-to-buffer "*gneiss-repl*") s)
    (error (delete-process process) (signal (car err) (cdr err)))))
;;;###autoload
(defun gneiss-jack-in (&optional root file)
  "Start a stdio server for ROOT and FILE (defaulting to this buffer)."
  (interactive)
  (let* ((file (or file buffer-file-name))
         (root (file-name-as-directory (expand-file-name (or root (gneiss-mode--project-root file)))))
         (module (gneiss-live--module)) (default-directory root)
         (s (gneiss-repl--make-session :root root :module module :owned t))
         (args (cl-loop for r in gneiss-source-roots
                        for path = (expand-file-name r root)
                        when (file-directory-p path) append (list "--root" path))))
    (when gneiss-repl--session (gneiss-disconnect))
    (gneiss-repl--attach s
                         (make-process :name "gneiss" :command (append (gneiss-repl--command)
                                                                       '("serve" "--stdio") args (and file (list file)))
                                       :connection-type 'pipe :coding 'utf-8-unix
                                       :stderr (get-buffer-create "*gneiss-server-stderr*") :noquery t))))
;;;###autoload
(defun gneiss-connect (host port &optional root)
  "Connect to a running server at HOST and PORT for ROOT."
  (interactive (list (read-string "Host: " "127.0.0.1") (read-number "Port: ")))
  (let ((module (gneiss-live--module))
        (root (file-name-as-directory (expand-file-name (or root (gneiss-mode--project-root buffer-file-name))))))
    (when gneiss-repl--session (gneiss-disconnect))
    (gneiss-repl--attach (gneiss-repl--make-session :root root :module module)
                         (open-network-stream "gneiss" nil host port :type 'plain))))
(defun gneiss-disconnect ()
  "Shut down an owned server, or close a network connection."
  (interactive)
  (let ((s gneiss-repl--session))
    (when s
      (let ((p (gneiss-repl--session-process s)))
        (when (process-live-p p)
          (when (gneiss-repl--session-owned s)
            (ignore-errors (gneiss-repl-request-sync 'shutdown nil s))
            (let ((deadline (+ (float-time) 1)))
              (while (and (process-live-p p) (< (float-time) deadline))
                (accept-process-output p 0.05))))
          (when (process-live-p p) (delete-process p))))
      (setq gneiss-repl--session nil))))
;;;###autoload
(defun gneiss-switch-to-repl ()
  "Display the REPL, starting a server if needed."
  (interactive)
  (if (and gneiss-repl--session (process-live-p (gneiss-repl--session-process gneiss-repl--session)))
      (pop-to-buffer "*gneiss-repl*") (gneiss-jack-in)))
(defun gneiss-repl--prompt (s)
  (format "%s[g%s]> " (gneiss-repl--session-module s) (gneiss-repl--session-generation s)))
(defun gneiss-repl--refresh-prompt (s)
  (let ((p (gneiss-repl--session-process s)))
    (when (buffer-live-p (process-buffer p))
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
    (looking-at "(\\(?:define\\|define-fn\\|define-type\\|define-record\\|decl\\)[ \t\n([]")))
(defun gneiss-repl--publish-text (payload)
  "Format a live publication or repair PAYLOAD for display."
  (let* ((tag (car-safe payload))
         (fields (if (symbolp tag) (cdr payload) payload)))
    (pcase tag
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
             (format "=> staged in candidate #%s — ready to commit! Press C-c C-p c (or c in *gneiss-repair*)" id)
           (format "=> staged in candidate #%s (%d condition(s) remaining)" id count))))
      ('committed
       (format "=> committed gen %s" (gneiss-repl--field 'gen fields)))
      (_ (format "=> %S" payload)))))
(defun gneiss-repl--eval-text (payload)
  (concat (or (gneiss-repl--field 'stdout payload) "")
          (or (gneiss-repl--field 'stderr payload) "")
          (format "=> %s : %s" (gneiss-repl--field 'value payload) (gneiss-repl--field 'ty payload))))
(defun gneiss-repl--input-sender (process input)
  (let* ((s (process-get process 'gneiss-session))
         (module (gneiss-repl--session-module s))
         (gneiss-repl--sending-input t))
    (condition-case err
        (let ((output
               (cond
                ((string-prefix-p "," input)
                 (let* ((parts (split-string (substring input 1) " +" t))
                        (command (car parts)) (arg (mapconcat #'identity (cdr parts) " ")))
                   (pcase command
                     ("module" (setf (gneiss-repl--session-module s) arg) arg)
                     ("inspect" (gneiss-live-inspect-root arg) "")
                     ("doc" (gneiss-live-describe-symbol arg) "")
                     (_ (format "%S" (gneiss-repl-request-sync
                                      (or (cdr (assoc command '(("status" . status) ("roots" . list-roots)
                                                                ("modules" . list-modules) ("gc" . gc-revisions))))
                                          (user-error "Unknown meta-command: %s" command)) nil s))))))
                ((gneiss-repl--top-level-form-p input)
                 (gneiss-repl--publish-text
                  (gneiss-repl-request-sync 'define-form
                                            `((module . ,module) (source . ,input)) s)))
                (t
                 (gneiss-repl--eval-text
                  (gneiss-repl-request-sync 'eval
                                            `((module . ,module) (expr . ,input)) s))))))
          (comint-output-filter process (concat output "\n")))
      (error (comint-output-filter process (concat (error-message-string err) "\n"))))
    (comint-output-filter process (gneiss-repl--prompt s))))
(define-derived-mode gneiss-repl-mode comint-mode "Gneiss-REPL"
  "Interactive Gneiss evaluation."
  :syntax-table gneiss-mode-syntax-table
  (setq-local font-lock-defaults '(gneiss-mode-font-lock-keywords))
  (setq-local comint-prompt-regexp "^[^\n]*\\[g[0-9]+\\]> ")
  (setq-local comint-input-sender #'gneiss-repl--input-sender)
  (setq-local syntax-propertize-function gneiss-mode--syntax-propertize-function))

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
  "Extract the active region or top-level form with any paired decl and docs."
  (if (use-region-p)
      (buffer-substring-no-properties (region-beginning) (region-end))
    (save-excursion
      (let ((origin (point)) start end name)
        (goto-char (point-min))
        (condition-case nil
            (while (<= (point) origin)
              (forward-comment (point-max))
              (setq start (point)) (forward-sexp) (setq end (point))
              (when (>= end origin) (goto-char (1+ origin))))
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
        (buffer-substring-no-properties start end)))))
(defun gneiss-live-define-form (&optional repair)
  "Publish the form or active region at point; stage it if REPAIR is non-nil."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (fields `((module . ,(gneiss-live--module)) (source . ,(gneiss-live--form-source))))
         (result (if (or repair (and (gneiss-repl--session-candidate s)
                                     (y-or-n-p "Stage this form in the active repair candidate? ")))
                     (gneiss-repair--request 'repair-define-form fields)
                   (gneiss-repl-request-sync 'define-form fields))))
    (message "%s" (gneiss-repl--publish-text result))
    result))
(defun gneiss-live-repair-define-form ()
  "Stage the source form at point in the active candidate."
  (interactive) (gneiss-live-define-form t))
(defun gneiss-live-load-module ()
  "Publish the entire current buffer, retaining its file path."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (source (save-restriction (widen) (buffer-substring-no-properties (point-min) (point-max))))
         (key (or buffer-file-name (gneiss-live--module)))
         (result (if (and (gneiss-repl--session-candidate s)
                          (y-or-n-p "Stage this buffer in the active repair candidate? "))
                     (gneiss-repair--request 'repair-edit `((edits . ((,key ,source)))))
                   (gneiss-repl-request-sync
                    'load-module
                    (append (and buffer-file-name `((path . ,buffer-file-name)))
                            `((source . ,source)))))))
    (message "%s" (gneiss-repl--publish-text result))
    result))
(defun gneiss-live-eval-last-sexp ()
  "Evaluate the region or expression before point in this module.
Top-level definitions route to `define-form' (or the active repair candidate)."
  (interactive)
  (let* ((expr (if (use-region-p)
                   (buffer-substring-no-properties (region-beginning) (region-end))
                 (buffer-substring-no-properties (save-excursion (backward-sexp) (point)) (point))))
         (module (gneiss-live--module)))
    (if (gneiss-repl--top-level-form-p expr)
        (let* ((s (gneiss-repl--current))
               (fields `((module . ,module) (source . ,expr)))
               (result (if (and (gneiss-repl--session-candidate s)
                                (y-or-n-p "Stage this form in the active repair candidate? "))
                           (gneiss-repair--request 'repair-define-form fields)
                         (gneiss-repl-request-sync 'define-form fields))))
          (message "%s" (gneiss-repl--publish-text result))
          result)
      (let ((result (gneiss-repl-request-sync 'eval `((module . ,module) (expr . ,expr)))))
        (message "%s" (gneiss-repl--eval-text result))
        result))))
(defun gneiss-live-type-at-point ()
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
(defun gneiss-live-describe-symbol (&optional name)
  "Describe NAME, defaulting to the symbol at point."
  (interactive)
  (let* ((name (or name (thing-at-point 'symbol t) (read-string "Symbol: ")))
         (info (gneiss-repl-request-sync 'describe-symbol `((module . ,(gneiss-live--module)) (name . ,name)))))
    (gneiss-repl--display "*gneiss-doc*"
                          (format "%s : %s" (gneiss-repl--field 'canonical-name info) (gneiss-repl--field 'ty info)) info)
    info))
(defun gneiss-repl--inspect (op fields)
  (let ((data (gneiss-repl-request-sync op fields)))
    (gneiss-repl--display "*gneiss-inspect*" "Gneiss value" data) data))
(defun gneiss-repl--read-root ()
  (completing-read "Root: " (mapcar (lambda (r) (gneiss-repl--field 'name (cdr r)))
                                    (gneiss-repl-request-sync 'list-roots)) nil t))
(defun gneiss-live-inspect-root (&optional root)
  "Inspect ROOT and its captures, provenance and retaining paths."
  (interactive)
  (gneiss-repl--inspect 'inspect-root `((root . ,(or root (gneiss-repl--read-root))))))
(defun gneiss-live-gc-revisions ()
  "Collect unreachable values, code and revisions."
  (interactive)
  (let ((report (gneiss-repl-request-sync 'gc-revisions)))
    (message "Gneiss GC: %S" report) report))

(defun gneiss-live-eldoc-function (callback &rest _ignored)
  "Asynchronously call CALLBACK with symbol documentation or its exact type."
  (let* ((s (gneiss-repl--current)) (module (gneiss-live--module))
         (name (thing-at-point 'symbol t)) (offset (gneiss-live--byte-offset))
         (fallback (lambda ()
                     (gneiss-repl-request 'type-at `((module . ,module) (offset . ,offset))
                                          (lambda (r) (funcall callback (and (eq (car r) 'ok) (gneiss-repl--field 'ty (cadr r))))) s))))
    (if name
        (gneiss-repl-request 'describe-symbol `((module . ,module) (name . ,name))
                             (lambda (r)
                               (if (eq (car r) 'ok)
                                   (let* ((info (cadr r)) (doc (gneiss-repl--field 'doc info)))
                                     (funcall callback (concat (gneiss-repl--field 'canonical-name info) " : "
                                                               (or (gneiss-repl--field 'ty info) "type")
                                                               (and doc (concat " — " (car (split-string doc "\n")))))))
                                 (funcall fallback))) s)
      (funcall fallback)) t))
(defun gneiss-live-completion-at-point ()
  "Return typed completions for the possibly qualified prefix at point."
  (let* ((end (point)) (start (save-excursion (skip-syntax-backward "w_") (point)))
         (items (gneiss-repl-request-sync 'completions
                                          `((module . ,(gneiss-live--module)) (prefix . ,(buffer-substring-no-properties start end)))))
         (table (mapcar (lambda (i) (cons (gneiss-repl--field 'label (cdr i)) (cdr i))) items)))
    (list start end (mapcar #'car table) :annotation-function
          (lambda (name) (let ((i (cdr (assoc name table))))
                           (format " : %s [%s]" (or (gneiss-repl--field 'detail i) "") (gneiss-repl--field 'kind i)))))))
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

(defun gneiss-repair--jump-to-symbol (s canonical)
  "Jump to the source location of CANONICAL definition (e.g. `app.use')."
  (when (and (stringp canonical) (string-match "\\`\\(.+\\)\\.\\([^.]+\\)\\'" canonical))
    (let* ((mod (match-string 1 canonical))
           (sym (match-string 2 canonical))
           (info (ignore-errors
                   (gneiss-repl-request-sync 'describe-symbol
                                             `((module . ,mod) (name . ,sym)) s)))
           (loc (and info (gneiss-repl--field 'location info)))
           (path (and loc (gneiss-repl--field 'path loc))))
      (when (and path (file-exists-p path))
        (find-file-other-window path)
        (goto-char (point-min))
        (forward-line (1- (gneiss-repl--field 'line loc)))
        (move-to-column (1- (gneiss-repl--field 'col loc)))
        t))))
(defun gneiss-repair--open-edit-buffer (s module)
  "Open a `gneiss-mode' buffer to write and stage a repair form in MODULE."
  (let ((buf (get-buffer-create "*gneiss-repair-edit*")))
    (with-current-buffer buf
      (gneiss-mode)
      (erase-buffer)
      (insert (format "; Repair form for module %s\n; Press C-c C-c to stage in candidate #%s, C-c C-k to cancel.\n\n"
                      module (gneiss-repl--session-candidate s)))
      (setq gneiss-repl--buffer-session s)
      (let ((map (copy-keymap (current-local-map))))
        (define-key map (kbd "C-c C-c")
                    (lambda ()
                      (interactive)
                      (let ((src (buffer-substring-no-properties (point-min) (point-max))))
                        (gneiss-repair--request 'repair-define-form
                                                `((module . ,module) (source . ,src)))
                        (kill-buffer (current-buffer)))))
        (define-key map (kbd "C-c C-k")
                    (lambda () (interactive) (kill-buffer (current-buffer))))
        (use-local-map map)))
    (pop-to-buffer buf)))
(defun gneiss-repl--repair-buffer (s fields)
  (let* ((status (or (gneiss-repl--field 'status fields) 'open))
         (id (or (gneiss-repl--field 'candidate fields) (gneiss-repl--session-candidate s)))
         (base (or (gneiss-repl--field 'base-gen fields) (gneiss-repl--session-base-gen s)))
         (conds (gneiss-repl--field 'conditions fields)))
    (with-current-buffer (get-buffer-create "*gneiss-repair*")
      (gneiss-repair-mode)
      (setq gneiss-repl--buffer-session s)
      (let ((inhibit-read-only t))
        (erase-buffer)
        (cond
         ((eq status 'committed)
          (insert (format "Gneiss repair candidate #%s — COMMITTED (gen %s)\n\n"
                          id (or (gneiss-repl--field 'gen fields) (gneiss-repl--session-generation s)))))
         ((and (eq status 'open) (null conds))
          (insert (format "Gneiss repair candidate #%s (base gen %s) — READY TO COMMIT (0 conditions)\n\n"
                          id base))
          (insert "Press `c` now to atomically commit all staged edits to the live session.\n\n"))
         (t
          (insert (format "Gneiss repair candidate #%s (base gen %s) — %s (%d condition(s))\n\n"
                          id base status (length conds)))
          (insert "Workflow:\n"
                  "  1. Jump to a broken caller (d or click below), edit in gneiss-mode, then C-c C-p d (or C-c C-c) to stage.\n"
                  "  2. For live root obstacles, press r (replace root) or x (release root).\n"
                  "  3. Once 0 conditions remain, press c (or C-c C-p c) to commit atomically.\n\n")))
        (insert "Keys:  d: edit caller   r: replace root   x: release root   c: commit\n"
                "       b: rebase        s: shelve         k: discard        g: refresh\n\n")
        (dolist (c conds)
          (when (eq (car-safe c) 'incompatible-caller)
            (let ((def (gneiss-repl--field 'def (cdr c))))
              (when def
                (insert "  -> ")
                (insert-text-button (format "Jump to %s" def) 'follow-link t
                                    'action (lambda (_) (gneiss-repair--jump-to-symbol s def)))
                (insert "\n")))))
        (when (cl-some (lambda (c) (eq (car-safe c) 'incompatible-caller)) conds)
          (insert "\n"))
        (gneiss-repl--render fields)
        (goto-char (point-min)))))
  (display-buffer "*gneiss-repair*"))
(defun gneiss-live-show-repair ()
  "Refresh and display the active repair candidate."
  (interactive)
  (let* ((s (gneiss-repl--current)) (id (gneiss-repl--session-candidate s)))
    (unless id (user-error "No active repair candidate"))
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
(defun gneiss-repair-define-form (&optional module source)
  "Stage SOURCE in MODULE, or jump to a broken caller / `gneiss-mode' edit buffer."
  (interactive)
  (cond
   ((and module source)
    (gneiss-repair--request 'repair-define-form `((module . ,module) (source . ,source))))
   ((derived-mode-p 'gneiss-mode)
    (gneiss-live-repair-define-form))
   (t
    (let* ((s (gneiss-repl--current))
           (id (gneiss-repl--session-candidate s))
           (status (and id (gneiss-repl-request-sync 'candidate-status `((candidate . ,id)) s)))
           (caller (cl-loop for c in (and status (gneiss-repl--field 'conditions status))
                            when (eq (car-safe c) 'incompatible-caller)
                            return (gneiss-repl--field 'def (cdr c)))))
      (if (and caller (gneiss-repair--jump-to-symbol s caller))
          (message "Edit %s and press C-c C-p d (or C-c C-c) to stage, then C-c C-p c to commit." caller)
        (gneiss-repair--open-edit-buffer s (or module (gneiss-repl--session-module s))))))))
(defun gneiss-repair-replace-root (root expr &optional module)
  "Stage replacement EXPR for ROOT in MODULE."
  (interactive (list (gneiss-repl--read-root) (read-string "Replacement expression: ") (read-string "Module: " (gneiss-live--module))))
  (gneiss-repair--request 'repair-replace-root
                          `((root . ,root) (expr . ,expr) (module . ,(or module (gneiss-live--module))))))
(defun gneiss-repair-release-root (root)
  "Stage release of ROOT."
  (interactive (list (gneiss-repl--read-root)))
  (gneiss-repair--request 'repair-release-root `((root . ,root))))
(defun gneiss-repair-retry () "Atomically commit the repaired candidate." (interactive) (gneiss-repair--request 'repair-retry))
(defun gneiss-repair-rebase () "Rebase the candidate onto the active generation." (interactive) (gneiss-repair--request 'repair-rebase))
(defun gneiss-repair-shelve () "Shelve the candidate." (interactive) (gneiss-repair--request 'repair-shelve))
(defun gneiss-repair-discard () "Discard the candidate." (interactive) (gneiss-repair--request 'repair-discard))
(defvar gneiss-repair-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("d" . gneiss-repair-define-form) ("r" . gneiss-repair-replace-root)
                       ("x" . gneiss-repair-release-root) ("c" . gneiss-repair-retry) ("b" . gneiss-repair-rebase)
                       ("s" . gneiss-repair-shelve) ("k" . gneiss-repair-discard) ("g" . gneiss-live-show-repair)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
(define-derived-mode gneiss-repair-mode special-mode "Gneiss-Repair" "Repair an incompatible live edit.")
(defvar gneiss-live-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("C-c C-c" . gneiss-live-define-form) ("C-c C-k" . gneiss-live-load-module)
                       ("C-c C-e" . gneiss-live-eval-last-sexp) ("C-x C-e" . gneiss-live-eval-last-sexp)
                       ("C-c C-z" . gneiss-switch-to-repl) ("C-c C-d d" . gneiss-live-describe-symbol)
                       ("C-c C-d t" . gneiss-live-type-at-point) ("C-c C-i" . gneiss-live-inspect-root)
                       ("C-c C-p C-p" . gneiss-live-show-repair) ("C-c C-p d" . gneiss-live-repair-define-form)
                       ("C-c C-p c" . gneiss-repair-retry) ("C-c C-p b" . gneiss-repair-rebase)
                       ("C-c C-g" . gneiss-live-gc-revisions)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
;;;###autoload
(define-minor-mode gneiss-live-mode
  "Use the live server for editing, documentation and navigation."
  :lighter " Gneiss-Live" :keymap gneiss-live-mode-map
  (if gneiss-live-mode
      (progn
        (setq gneiss-repl--buffer-session (gneiss-repl--current))
        (add-hook 'eldoc-documentation-functions #'gneiss-live-eldoc-function nil t)
        (add-hook 'completion-at-point-functions #'gneiss-live-completion-at-point nil t)
        (add-hook 'xref-backend-functions #'gneiss-live--xref-backend nil t))
    (remove-hook 'eldoc-documentation-functions #'gneiss-live-eldoc-function t)
    (remove-hook 'completion-at-point-functions #'gneiss-live-completion-at-point t)
    (remove-hook 'xref-backend-functions #'gneiss-live--xref-backend t)))
(defun gneiss-repl--maybe-enable ()
  (when (and (derived-mode-p 'gneiss-mode) gneiss-repl--session
             (process-live-p (gneiss-repl--session-process gneiss-repl--session))
             (file-in-directory-p (or buffer-file-name default-directory)
                                  (gneiss-repl--session-root gneiss-repl--session)))
    (gneiss-live-mode 1)))
(add-hook 'gneiss-mode-hook #'gneiss-repl--maybe-enable)
(provide 'gneiss-repl)
;;; gneiss-repl.el ends here
