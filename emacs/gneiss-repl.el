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
(cl-defstruct (gneiss-repl--session (:constructor gneiss-repl--make-session))
  process root (module "user") (generation 0) candidate base-gen shelved-candidates conditions repair-index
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
      (let ((id (gneiss-repl--field 'candidate fields)))
        (setf (gneiss-repl--session-candidate s) id
              (gneiss-repl--session-base-gen s) (gneiss-repl--field 'base-gen fields)
              (gneiss-repl--session-shelved-candidates s)
              (delete id (gneiss-repl--session-shelved-candidates s)))
        (gneiss-repl--repair-buffer s fields)))
    (when (memq tag '(committed discarded shelved))
      (let ((id (or (gneiss-repl--field 'candidate fields)
                    (gneiss-repl--session-candidate s))))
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
    (force-mode-line-update t)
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
             (format "=> staged in candidate #%s — READY TO COMMIT — press C-c C-p c" id)
           (format "=> staged in candidate #%s (%d condition(s) remaining)" id count))))
      ('shelved
       (format "=> shelved candidate #%s (use C-c C-p b to rebase & resume)"
               (gneiss-repl--field 'candidate fields)))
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
  "Extract the top-level form at point with any paired decl and docs."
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
      (buffer-substring-no-properties start end))))
(defun gneiss-live--send-source (source &optional repair)
  "Send SOURCE as top-level definition(s) or an expression in this module."
  (let ((module (gneiss-live--module)))
    (if (gneiss-repl--top-level-form-p source)
        (let* ((s (gneiss-repl--current))
               (fields `((module . ,module) (source . ,source)))
               (result (if (or repair (gneiss-repl--session-candidate s))
                           (gneiss-repair--request 'repair-define-form fields)
                         (gneiss-repl-request-sync 'define-form fields))))
          (message "%s" (gneiss-repl--publish-text result))
          result)
      (let ((result (gneiss-repl-request-sync 'eval `((module . ,module) (expr . ,source)))))
        (message "%s" (gneiss-repl--eval-text result))
        result))))
(defun gneiss-live-define-form (&optional repair)
  "Publish the top-level form at point; stage it if REPAIR is non-nil."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (fields `((module . ,(gneiss-live--module)) (source . ,(gneiss-live--form-source))))
         (result (if (or repair (gneiss-repl--session-candidate s))
                     (gneiss-repair--request 'repair-define-form fields)
                   (gneiss-repl-request-sync 'define-form fields))))
    (message "%s" (gneiss-repl--publish-text result))
    result))
(defun gneiss-live-eval-region (start end)
  "Send region START..END to the live server (forms or expression)."
  (interactive "r")
  (gneiss-live--send-source (buffer-substring-no-properties start end)))
(defun gneiss-live-repair-define-form ()
  "Stage the source form at point in the active candidate."
  (interactive) (gneiss-live-define-form t))
(defun gneiss-live-load-module ()
  "Publish the entire current buffer, retaining its file path."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (source (save-restriction (widen) (buffer-substring-no-properties (point-min) (point-max))))
         (key (or buffer-file-name (gneiss-live--module)))
         (result (if (gneiss-repl--session-candidate s)
                     (gneiss-repair--request 'repair-edit `((edits . ((,key ,source)))))
                   (gneiss-repl-request-sync
                    'load-module
                    (append (and buffer-file-name `((path . ,buffer-file-name)))
                            `((source . ,source)))))))
    (message "%s" (gneiss-repl--publish-text result))
    result))
(defun gneiss-live-eval-last-sexp ()
  "Evaluate the sexp immediately before point in this module.
Top-level definitions route to `define-form' (or the active repair candidate)."
  (interactive)
  (gneiss-live--send-source
   (buffer-substring-no-properties (save-excursion (backward-sexp) (point)) (point))))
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
(defun gneiss-repair--insert-item (item)
  (let ((start (point)) (fields (cdr item)))
    (pcase (car item)
      ('incompatible-caller
       (insert (format "  [ ] %s  %s\n      %s: %s  ->  %s\n"
                       (gneiss-repl--field 'def fields) (gneiss-repair--location-text item)
                       (gneiss-repl--field 'changed-target fields)
                       (or (gneiss-repl--field 'expected-ty fields) "unknown")
                       (or (gneiss-repl--field 'actual-ty fields) "removed"))))
      ('compile-error
       (insert (format "  [ ] %s\n      %s\n" (gneiss-repair--location-text item)
                       (gneiss-repl--field 'message fields))))
      (_ (insert (format "  [ ] root %S  %s  (%s)\n"
                         (gneiss-repl--field 'root fields)
                         (if (eq (car item) 'live-value-obstacle)
                             (concat "changed type " (gneiss-repl--field 'type-name fields))
                           (gneiss-repl--field 'reason fields))
                         (gneiss-repair--path-text (gneiss-repl--field 'path fields))))))
    (add-text-properties start (point)
                         (list 'gneiss-repair-item item 'mouse-face 'highlight
                               'help-echo "RET or mouse-1: visit repair item"))))
(defun gneiss-repl--repair-buffer (s fields)
  (let ((conds (gneiss-repl--field 'conditions fields)))
    (setf (gneiss-repl--session-conditions s) conds
          (gneiss-repl--session-repair-index s) nil)
    (with-current-buffer (get-buffer-create "*gneiss-repair*")
      (let ((old-point (point)))
        (gneiss-repair-mode)
        (setq gneiss-repl--buffer-session s)
        (let ((inhibit-read-only t))
          (erase-buffer)
          (insert (format "Gneiss repair candidate #%s (base gen %s) — %s\n\n"
                          (gneiss-repl--session-candidate s) (gneiss-repl--session-base-gen s)
                          (if conds (format "%d items remaining" (length conds))
                            "READY TO COMMIT (0 items remaining)")))
          (insert "n/p: next/prev   RET: visit file   r: replace root   x: release root   c: commit   b: rebase   s: shelve   k: discard   g: refresh\n\n")
          (dolist (section '(("Callers & Compile Errors" incompatible-caller compile-error)
                             ("Live Roots" live-value-obstacle live-closure-obstacle)))
            (let ((items (cl-remove-if-not (lambda (item) (memq (car item) (cdr section))) conds)))
              (when items
                (insert (car section) "\n")
                (mapc #'gneiss-repair--insert-item items)
                (insert "\n"))))
          (goto-char (min old-point (point-max)))))))
  (force-mode-line-update t)
  (display-buffer "*gneiss-repair*"))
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
  (if (not (gneiss-repair--source-item-p item))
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
  (let ((item (get-text-property (point) 'gneiss-repair-item)))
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
  "Stage SOURCE in MODULE, or visit the next caller needing repair."
  (interactive)
  (cond ((and module source)
         (gneiss-repair--request 'repair-define-form `((module . ,module) (source . ,source))))
        ((derived-mode-p 'gneiss-mode) (gneiss-live-repair-define-form))
        (t (gneiss-live-repair-next))))
(defvar gneiss-live-mode-map)
(defvar-local gneiss-repair--replacement nil)
(defun gneiss-repair--stage-replacement ()
  "Stage the replacement expression from this buffer."
  (interactive)
  (pcase-let ((`(,root ,module ,candidate) gneiss-repair--replacement))
    (unless (equal candidate (gneiss-repl--session-candidate (gneiss-repl--current)))
      (user-error "This replacement belongs to a different repair candidate"))
    (gneiss-repair-replace-root root (buffer-substring-no-properties (point-min) (point-max)) module)
    (kill-buffer (current-buffer))))
(defun gneiss-repair--cancel-replacement ()
  "Cancel the root replacement buffer."
  (interactive) (set-buffer-modified-p nil) (kill-buffer (current-buffer)))
(defun gneiss-repair-replace-root (&optional root expr module)
  "Stage EXPR for ROOT, or open a source buffer for its replacement."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (root (or root (gneiss-repair--root-at-point) (gneiss-repl--read-root)))
         (module (or module (gneiss-repl--session-module s))))
    (if expr
        (gneiss-repair--request 'repair-replace-root `((root . ,root) (expr . ,expr) (module . ,module)))
      (unless (gneiss-repl--session-candidate s) (user-error "No active repair candidate"))
      (let* ((info (gneiss-repl-request-sync 'inspect-root `((root . ,root)) s))
             (buffer (get-buffer-create (format "*gneiss-replace-root: %s*" root))))
        (with-current-buffer buffer
          (unless (derived-mode-p 'gneiss-mode) (gneiss-mode))
          (setq gneiss-repl--buffer-session s)
          (when (= (buffer-size) 0)
            (insert (mapconcat (lambda (line) (concat "; " line))
                               (split-string (format "Replace root %S: %s : %s\nC-c C-c to stage replacement expression; C-c C-k to cancel."
                                                     root (gneiss-repl--field 'summary info)
                                                     (gneiss-repl--field 'ty info)) "\n") "\n") "\n\n"))
          (setq gneiss-repair--replacement (list root module (gneiss-repl--session-candidate s)))
          (setq-local minor-mode-overriding-map-alist
                      `((gneiss-live-mode . ,(let ((map (copy-keymap gneiss-live-mode-map)))
                                               (define-key map (kbd "C-c C-c") #'gneiss-repair--stage-replacement)
                                               (define-key map (kbd "C-c C-k") #'gneiss-repair--cancel-replacement) map))))
          (gneiss-live-mode 1))
        (pop-to-buffer buffer)))))
(defun gneiss-repair-release-root (&optional root)
  "Stage release of ROOT, defaulting to the root at point."
  (interactive)
  (gneiss-repair--request 'repair-release-root
                          `((root . ,(or root (gneiss-repair--root-at-point) (gneiss-repl--read-root))))))
(defun gneiss-repair-retry () "Atomically commit the repaired candidate." (interactive) (gneiss-repair--request 'repair-retry))
(defun gneiss-repair-rebase ()
  "Rebase the open candidate or resume the most recently shelved one."
  (interactive)
  (let* ((s (gneiss-repl--current))
         (id (or (gneiss-repl--session-candidate s) (car (gneiss-repl--session-shelved-candidates s)))))
    (unless id (user-error "No open or shelved repair candidate"))
    (gneiss-repl-request-sync 'repair-rebase `((candidate . ,id)) s)))
(defun gneiss-repair-shelve () "Shelve the candidate." (interactive) (gneiss-repair--request 'repair-shelve))
(defun gneiss-repair-discard () "Discard the candidate." (interactive) (gneiss-repair--request 'repair-discard))
(defvar gneiss-repair-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("n" . gneiss-repair-next-item) ("p" . gneiss-repair-previous-item)
                       ("RET" . gneiss-repair-visit-item) ("<mouse-1>" . gneiss-repair-mouse-visit)
                       ("d" . gneiss-repair-define-form) ("r" . gneiss-repair-replace-root)
                       ("x" . gneiss-repair-release-root) ("c" . gneiss-repair-retry) ("b" . gneiss-repair-rebase)
                       ("s" . gneiss-repair-shelve) ("k" . gneiss-repair-discard) ("g" . gneiss-live-show-repair)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
(define-derived-mode gneiss-repair-mode special-mode "Gneiss-Repair" "Repair an incompatible live edit.")
(defvar gneiss-live-mode-map
  (let ((map (make-sparse-keymap)))
    (dolist (binding '(("C-c C-c" . gneiss-live-define-form) ("C-c C-r" . gneiss-live-eval-region)
                       ("C-c C-k" . gneiss-live-load-module)
                       ("C-c C-e" . gneiss-live-eval-last-sexp) ("C-x C-e" . gneiss-live-eval-last-sexp)
                       ("C-c C-z" . gneiss-switch-to-repl) ("C-c C-d d" . gneiss-live-describe-symbol)
                       ("C-c C-d t" . gneiss-live-type-at-point) ("C-c C-i" . gneiss-live-inspect-root)
                       ("C-c C-p C-p" . gneiss-live-show-repair) ("C-c C-p d" . gneiss-live-repair-define-form)
                       ("C-c C-p n" . gneiss-live-repair-next) ("C-c C-p c" . gneiss-repair-retry) ("C-c C-p b" . gneiss-repair-rebase)
                       ("C-c C-g" . gneiss-live-gc-revisions)))
      (define-key map (kbd (car binding)) (cdr binding))) map))
(defun gneiss-live--lighter ()
  (let* ((s (or gneiss-repl--buffer-session gneiss-repl--session))
         (id (and s (gneiss-repl--session-candidate s)))
         (count (and id (length (gneiss-repl--session-conditions s)))))
    (if id (format " Gneiss-Live[Repair #%s: %s]" id
                   (if (= count 0) "READY" (format "%s left" count)))
      " Gneiss-Live")))
;;;###autoload
(define-minor-mode gneiss-live-mode
  "Use the live server for editing, documentation and navigation."
  :lighter (:eval (gneiss-live--lighter)) :keymap gneiss-live-mode-map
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
