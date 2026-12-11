;;; gneiss-repl-test.el --- Live client integration tests -*- lexical-binding: t; -*-

;;; Commentary:
;; Build with cargo build, then run:
;; emacs --batch -L emacs -l ert -l gneiss-mode-test -l gneiss-repl-test \
;;   -f ert-run-tests-batch-and-exit
;; Real servers exercise the Emacs adapters; kernel semantics are covered in Rust.

;;; Code:

(require 'ert)
(require 'gneiss-repl)

(defconst gneiss-repl-test--binary
  (expand-file-name "../target/debug/gneiss"
                    (file-name-directory (or load-file-name buffer-file-name)))
  "Fresh debug executable used by transport tests.")

(defun gneiss-repl-test--field (key payload)
  "Read KEY from canonical wire PAYLOAD."
  (cadr (assq key payload)))

(defun gneiss-repl-test--wait (predicate &optional process)
  "Wait boundedly for PREDICATE, servicing PROCESS output."
  (let ((deadline (+ (float-time) 5)))
    (while (and (not (funcall predicate)) (< (float-time) deadline))
      (accept-process-output process 0.01))
    (should (funcall predicate))))

(defun gneiss-repl-test--eval (expression &optional module)
  "Evaluate EXPRESSION in MODULE and return its preview."
  (gneiss-repl-test--field
   'value (gneiss-repl-request-sync
           'eval `((expr . ,expression) (module . ,(or module "app"))))))

(defun gneiss-repl-test--press-and-echo (key)
  "Press KEY interactively and capture the final echo for batch assertions."
  (let (echo)
    (cl-letf (((symbol-function 'message)
               (lambda (format &rest args)
                 (setq echo (and format (apply #'format format args))))))
      (call-interactively (key-binding (kbd key))))
    echo))

(defun gneiss-repl-test--cleanup ()
  "Close the test session and its presentation buffers."
  (ignore-errors (gneiss-disconnect))
  (dolist (name '("*gneiss-repl*" "*gneiss-doc*" "*gneiss-inspect*"
                  "*gneiss-repair*" "*gneiss-errors*"))
    (when-let* ((buffer (get-buffer name)))
      (with-current-buffer buffer (set-buffer-modified-p nil))
      (kill-buffer buffer))))

(ert-deftest gneiss-repl-quote-canonical-escapes ()
  (should (equal (gneiss-repl--quote-string "") "\"\""))
  (should (equal (gneiss-repl--quote-string "\\\"\n\r\t\0λ😀")
                 "\"\\\\\\\"\\n\\r\\t\\0λ😀\""))
  (should-not (string-match-p "\n" (gneiss-repl--quote-string "line\nline"))))

(ert-deftest gneiss-repl-filter-chunking-and-request-ids ()
  (let* ((session (gneiss-repl--make-session))
         (process (make-pipe-process :name "gneiss-framing-test" :noquery t))
         responses)
    (unwind-protect
        (progn
          (process-put process 'gneiss-session session)
          (puthash 7 (lambda (result) (push (cons 7 result) responses))
                   (gneiss-repl--session-pending session))
          (puthash 8 (lambda (result) (push (cons 8 result) responses))
                   (gneiss-repl--session-pending session))
          (gneiss-repl--filter process "(res 8 (ok ((value \"λ")
          (should-not responses)
          (gneiss-repl--filter
           process "\"))))\n(res 7 (ok ((value \"first\"))))\n(res")
          (should (equal responses '((7 ok ((value "first")))
                                    (8 ok ((value "λ"))))))
          (should (equal (gneiss-repl--session-input session) "(res"))
          (should (= (hash-table-count (gneiss-repl--session-pending session)) 0)))
      (delete-process process))))

(ert-deftest gneiss-repl-request-timeout-cleans-pending ()
  (let ((session (gneiss-repl--make-session))
        (gneiss-repl-request-timeout 0))
    (cl-letf (((symbol-function 'gneiss-repl-request)
               (lambda (_op _fields callback &optional _session)
                 (puthash 1 callback (gneiss-repl--session-pending session))
                 1)))
      (let ((error (should-error (gneiss-repl-request-sync 'status nil session)
                                 :type 'gneiss-repl-error)))
        (should (eq (cadr error) 'timeout))
        (should (equal (nth 2 error) "Request timed out")))
      (should (= (hash-table-count (gneiss-repl--session-pending session)) 0)))))

(ert-deftest gneiss-repl-early-unwind-sends-interrupt ()
  (dolist (reason '(timeout quit interrupt-timeout))
    (let* ((process (make-pipe-process :name "gneiss-interrupt-test" :noquery t))
           (session (gneiss-repl--make-session :process process))
           (gneiss-repl-eval-timeout (unless (eq reason 'quit) 0))
           (gneiss-repl-request-timeout 0)
           sent caught)
      (unwind-protect
          (cl-letf (((symbol-function 'process-send-string)
                     (lambda (_process text) (push (read text) sent)))
                    ((symbol-function 'accept-process-output)
                     (lambda (&rest _) (signal 'quit nil))))
            (if (eq reason 'quit)
                (condition-case nil
                    (gneiss-repl-request-sync 'eval '((expr . "(spin 0)")) session)
                  (quit (setq caught t)))
              (let ((error (should-error
                            (gneiss-repl-request-sync
                             (if (eq reason 'interrupt-timeout) 'interrupt 'eval) nil session)
                            :type 'gneiss-repl-error)))
                (should (eq (cadr error) 'timeout))
                (should (equal (nth 2 error) "Request timed out"))))
            (when (eq reason 'quit) (should caught))
            (should-not (gethash 1 (gneiss-repl--session-pending session)))
            (if (eq reason 'interrupt-timeout)
                (progn
                  (should (equal sent '((req 1 interrupt))))
                  (should-not (gneiss-repl--session-needs-reconciliation session)))
              ;; No status/reconciliation request may precede the interrupt.
              (should (equal (car sent) '(req 2 interrupt)))
              (should (= (length sent) 2))
              (should (gneiss-repl--session-needs-reconciliation session))
              (should (= (hash-table-count (gneiss-repl--session-pending session)) 1))))
        (delete-process process)))))

(ert-deftest gneiss-repl-quit-restores-prompt ()
  (let* ((process (make-pipe-process :name "gneiss-quit-test" :noquery t))
         (session (gneiss-repl--make-session :process process))
         output caught)
    (unwind-protect
        (progn
          (process-put process 'gneiss-session session)
          (cl-letf (((symbol-function 'gneiss-repl-request-sync)
                     (lambda (&rest _) (signal 'quit nil)))
                    ((symbol-function 'comint-output-filter)
                     (lambda (_process text) (push text output))))
            (condition-case nil
                (gneiss-repl--input-sender process "(spin 0)")
              (quit (setq caught t)))
            (should caught)
            (should (equal output (list (gneiss-repl--prompt session))))))
      (delete-process process))))

(ert-deftest gneiss-repl-stdio-interrupt-recovery ()
  (let* ((directory (make-temp-file (format "gneiss-interrupt-%s-" (emacs-pid)) t))
         (session (gneiss-repl--make-session :root directory :owned t))
         (gneiss-repl-request-timeout 2)
         (process (make-process
                   :name "gneiss-interrupt-live"
                   :command (list gneiss-repl-test--binary "serve" "--stdio"
                                  "--frontend" "seed" "--no-stdlib")
                   :connection-type 'pipe :coding 'utf-8-unix :noquery t)))
    (unwind-protect
        (progn
          (gneiss-repl--attach session process)
          (gneiss-repl-request-sync
           'define-form '((module . "user") (source . "(define (spin n) (spin (+ n 1)))")))
          (gneiss-repl-request-sync 'eval '((expr . "42") (bind-root . "saved")))
          (let ((generation (gneiss-repl--session-generation session))
                (gneiss-repl-eval-timeout 0.05))
            (let ((error (should-error
                          (gneiss-repl-request-sync 'eval '((expr . "(spin 0)") (bind-root . "saved")))
                          :type 'gneiss-repl-error)))
              (should (eq (cadr error) 'timeout)))
            (gneiss-repl-request-sync
             'define-form '((module . "user") (source . "(define answer 43)")))
            (should (= (gneiss-repl--session-generation session) (1+ generation))))
          (should (equal (gneiss-repl-test--eval "saved" "user") "42"))
          (should (equal (gneiss-repl-test--eval "answer" "user") "43"))
          ;; The explicit REPL key sends asynchronously while eval is pending.
          (let (result)
            (gneiss-repl-request 'eval '((expr . "(spin 0)")) (lambda (response) (setq result response)))
            (with-current-buffer "*gneiss-repl*"
              (should (eq (key-binding (kbd "C-c C-c")) #'gneiss-repl-interrupt))
              (call-interactively (key-binding (kbd "C-c C-c"))))
            (gneiss-repl-test--wait (lambda () result) process)
            (should (eq (car result) 'err))
            (should (eq (cadr result) 'runtime-trap))
            (should (equal (nth 2 result) "execution interrupted")))
          (should (equal (gneiss-repl-test--eval "saved" "user") "42")))
      (gneiss-repl-test--cleanup)
      (when (process-live-p process) (delete-process process))
      (delete-directory directory t))))

(ert-deftest gneiss-live-interactive-errors ()
  (let ((session (gneiss-repl--make-session :candidate 1 :base-gen 1))
        (diagnostic '(invalid-request "Expected Int" (title "TYPE MISMATCH")
                                      (span ((start 3) (end 6))) (hint "Use str->int."))))
    (with-temp-buffer
      (gneiss-mode)
      (use-local-map gneiss-live-mode-map)
      (insert "wrong")
      (push-mark (point-min) t t)
      (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () session))
                ((symbol-function 'gneiss-repl-request-sync)
                 (lambda (&rest _) (signal 'gneiss-repl-error diagnostic))))
        (dolist (key '("C-c C-r" "C-c C-e" "C-c C-d d" "C-c C-d t" "C-c C-i"
                       "C-c C-k" "C-c C-g" "C-c C-p b" "C-c C-p s" "C-c C-p k"))
          (should (equal (gneiss-repl-test--press-and-echo key)
                         "Error [TYPE MISMATCH]: Expected Int  Hint: Use str->int.")))))))

(ert-deftest gneiss-live-diagnostic-note-buttons ()
  (let* ((s (gneiss-repl--make-session :candidate 1 :base-gen 1))
         (note '(note (location ((path "app.gneiss") (line 2) (col 1)))
                      (label "declared here")))
         (item `(compile-error (location ((path "app.gneiss") (line 4) (col 9)))
                               (title "TYPE MISMATCH") (message "Expected String")
                               (notes (,note)) (hint "Use int->str."))))
    (unwind-protect
        (save-window-excursion
          (gneiss-errors--display s (list item))
          (gneiss-repl--repair-buffer s `((conditions (,item))))
          (dolist (name '("*gneiss-errors*" "*gneiss-repair*"))
            (with-current-buffer name
              (goto-char (point-min))
              (should (search-forward "app.gneiss:4:9"))
              (should (search-forward "[TYPE MISMATCH] Expected String"))
              (should (search-forward "app.gneiss:2:1"))
              (let ((button (button-at (1- (point)))) visited)
                (should button)
                (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () s))
                          ((symbol-function 'gneiss-repair--visit)
                           (lambda (session target) (setq visited (list session target)))))
                  (button-activate button)
                  (should (equal visited (list s note)))
                  (setq visited nil)
                  (search-forward "declared here")
                  (backward-char)
                  (call-interactively (key-binding (kbd "RET")))
                  (should (equal visited (list s note)))))
              (search-forward "Hint: Use int->str.")
              (should (eq (get-text-property (1- (point)) 'face) 'shadow)))))
      (gneiss-repl-test--cleanup))))

(ert-deftest gneiss-live-external-stdlib-discovery ()
  (let* ((process-environment (copy-sequence process-environment))
         (root (file-name-directory gneiss-repl-test--binary))
         (library (expand-file-name "../../stdlib" root))
         (gneiss-source-roots nil)
         (gneiss-stdlib-dir nil))
    (setenv "GNEISS_LIB" library)
    (should (equal (gneiss-mode--source-directories temporary-file-directory) (list library)))
    (let ((gneiss-stdlib-dir temporary-file-directory))
      (should (equal (gneiss-mode--source-directories root)
                     (list (directory-file-name temporary-file-directory)))))))

(ert-deftest gneiss-live-other-project-load-prompts ()
  (let* ((root (make-temp-file "gneiss-active-project-" t))
         (other (make-temp-file (expand-file-name "nested-" root) t))
         (process (make-pipe-process :name "gneiss-project-test" :noquery t))
         (gneiss-repl--session (gneiss-repl--make-session :root root :process process))
         prompted)
    (unwind-protect
        (progn
          (write-region "(project (name \"active\"))" nil
                        (expand-file-name "gneiss-project.sexp" root) nil 'silent)
          (write-region "(project (name \"other\"))" nil
                        (expand-file-name "gneiss-project.sexp" other) nil 'silent)
          (with-temp-buffer
            (setq buffer-file-name (expand-file-name "main.gneiss" other))
            (gneiss-mode)
            (should-not (bound-and-true-p gneiss-live-mode))
            (cl-letf (((symbol-function 'y-or-n-p)
                       (lambda (prompt) (setq prompted prompt) nil)))
              (call-interactively (key-binding (kbd "C-c C-k")))
              (should (string-match-p (regexp-quote other) prompted)))
            (setq buffer-file-name (expand-file-name "main.gneiss" root))
            (gneiss-repl--maybe-enable)
            (should gneiss-live-mode)
            (should (eq (key-binding (kbd "C-c C-k")) #'gneiss-live-load-module))))
      (delete-process process)
      (delete-directory other t)
      (delete-directory root t))))

(ert-deftest gneiss-jack-in-sysroot-and-legacy-arguments ()
  (dolist (config '(automatic environment custom legacy))
    (let* ((process-environment (copy-sequence process-environment))
           (gneiss-source-roots nil)
           (gneiss-stdlib-dir (and (eq config 'legacy) temporary-file-directory))
           (gneiss-sysroot-dir (and (eq config 'custom) "/custom"))
           (gneiss-repl--session nil)
           command directory)
      (setenv "GNEISS_HOME" (and (memq config '(environment custom)) "/environment"))
      (setenv "GNEISS_LIB" nil)
      (cl-letf (((symbol-function 'gneiss-repl--command) (lambda () '("gneiss")))
                ((symbol-function 'gneiss-repl--attach) (lambda (&rest _) nil))
                ((symbol-function 'make-process)
                 (lambda (&rest options)
                   (setq command (plist-get options :command)
                         directory default-directory))))
        (gneiss-jack-in temporary-file-directory)
        (should (equal directory (file-name-as-directory temporary-file-directory)))
        (should (equal command
                       (append '("gneiss" "serve" "--stdio")
                               (pcase config
                                 ('automatic nil)
                                 ('environment '("--sysroot" "/environment"))
                                 ('custom '("--sysroot" "/custom"))
                                 ('legacy (list "--root" (directory-file-name temporary-file-directory)))))))))))

(ert-deftest gneiss-disconnect-after-session-reload ()
  (let* ((process (make-pipe-process :name "gneiss-stale" :noquery t))
         (gneiss-repl--session (record 'gneiss-repl--session process default-directory)))
    (unwind-protect
        (with-temp-buffer
          (setq gneiss-repl--buffer-session gneiss-repl--session)
          (gneiss-disconnect)
          (should-not (process-live-p process))
          (should-not gneiss-repl--buffer-session)
          (should-not gneiss-repl--session))
      (delete-process process))))

(ert-deftest gneiss-live-offset-is-zero-based-utf8 ()
  (with-temp-buffer
    (insert "λ😀x")
    (goto-char (point-min))
    (should (= (gneiss-live--byte-offset) 0))
    (forward-char)
    (should (= (gneiss-live--byte-offset) 2))
    (forward-char)
    (should (= (gneiss-live--byte-offset) 6))
    (forward-char)
    (should (= (gneiss-live--byte-offset) 7))))

(ert-deftest gneiss-live-extract-paired-declaration-and-doc ()
  (dolist (definition '("(define (bump x) (+ x 1))"
                        "(define-fn bump [(x) (+ x 1)])"
                        "(define bump (fn [x] (+ x 1)))"))
    (with-temp-buffer
      (gneiss-mode)
      (insert "(module app)\n(define other 0)\n\n"
              "; Increment λ\n; Second doc line\n"
              "(decl bump : Int -> Int)\n" definition "\n")
      (let ((expected (concat "; Increment λ\n; Second doc line\n"
                              "(decl bump : Int -> Int)\n" definition)))
        ;; Point inside the define grabs preceding decl + docs.
        (goto-char (point-max))
        (search-backward "(+ x")
        (should (equal (gneiss-live--form-source) expected))
        ;; Point on the decl grabs following paired define + docs too.
        (goto-char (point-min))
        (search-forward "(decl bump")
        (should (equal (gneiss-live--form-source) expected))
        (should (equal (gneiss-live--module) "app"))))))

(ert-deftest gneiss-live-extract-does-not-steal-other-declaration ()
  (with-temp-buffer
    (gneiss-mode)
    (insert "(module app)\n(decl other : Int)\n(define (bump x) (+ x 1))")
    (search-backward "(+ x")
    (should (equal (gneiss-live--form-source) "(define (bump x) (+ x 1))"))))

(ert-deftest gneiss-repl-top-level-form-detection ()
  (should (gneiss-repl--top-level-form-p "(define (f x) (+ x 1))"))
  (should (gneiss-repl--top-level-form-p "; doc\n(decl f : Int -> Int)\n(define (f x) x)"))
  (should (gneiss-repl--top-level-form-p "(define-type Color Red Blue)"))
  (should (gneiss-repl--top-level-form-p "(define-record Point [x : Int])"))
  (dolist (form '("(define-sig Ord (type T))"
                  "(define-struct IntOrd (define compare -))"
                  "(define-functor (MakeMap [K : Ord]) (define empty 0))"
                  "(define-syntax identity (syntax-rules [] [(identity x) x]))"))
    (should (gneiss-repl--top-level-form-p (concat "; Attached docs\n" form))))
  (should-not (gneiss-repl--top-level-form-p "(+ 1 2)"))
  (should-not (gneiss-repl--top-level-form-p "(let [x 1] x)")))

(ert-deftest gneiss-live-module-members-send-enclosing-file-form ()
  (dolist (example
           '(("(define-sig Ord\n  (type T)\n  (decl compare : T -> T -> Int))"
              "type T" "decl compare")
             ("(define-struct IntOrd\n  (type T = Int)\n  (decl compare : T -> T -> Int)\n  (define (compare x y) (- x y)))"
              "type T" "decl compare" "(- x y)")
             ("(define-functor (MakeMap [K : Ord])\n  (define-struct Inner\n    (decl compare : K.T -> K.T -> Int)\n    (define (compare x y) (K.compare x y))))"
              "K : Ord" "decl compare" "(K.compare x y)")))
    (with-temp-buffer
      (gneiss-mode)
      (use-local-map gneiss-live-mode-map)
      (let* ((form (car example))
             (expected (concat "; Module docs λ\n; Second line\n" form)))
        (insert "(module app)\n(define sibling 42)\n\n" expected
                "\n\n; Following docs\n(define other 0)\n")
        (dolist (needle (cdr example))
          (goto-char (point-min))
          (search-forward needle)
          (let (sent)
            (cl-letf (((symbol-function 'gneiss-live--send-definition)
                       (lambda (source repair)
                         (should-not repair)
                         (setq sent source))))
              (call-interactively (key-binding (kbd "C-c C-c"))))
            (should (equal sent expected))))))))

(ert-deftest gneiss-repl-stdio-live-development ()
  (should (file-executable-p gneiss-repl-test--binary))
  (let* ((directory (make-temp-file (format "gneiss-emacs-%s-" (emacs-pid)) t))
         (file (expand-file-name "app.gneiss" directory))
         (consumer (expand-file-name "consumer.gneiss" directory))
         (source (concat "(module app)\n(export bump use)\n"
                         "; Increment λ 😀\n(decl bump : Int -> Int)\n"
                         "(define (bump x) (+ x 1))\n"
                         "(define (use x) (+ (bump x) 1))\n"))
         (gneiss-executable gneiss-repl-test--binary)
         (gneiss-source-roots (list directory))
         (default-directory (file-name-as-directory directory))
         buffer consumer-buffer process)
    (unwind-protect
        (progn
          (with-temp-file (expand-file-name "gneiss-project.sexp" directory)
            (insert "(project (name \"ert\"))"))
          (with-temp-file file (insert source))
          (with-temp-file consumer
            (insert "(module consumer)\n(import app)\n(define (call x) (app.bump x))\n"))
          (setq buffer (find-file-noselect file))
          (with-current-buffer buffer
            (gneiss-mode)
            (gneiss-jack-in directory consumer))
          (setq process (gneiss-repl--session-process gneiss-repl--session))
          (should (process-live-p process))
          (with-current-buffer buffer (should gneiss-live-mode))
          (should (equal (gneiss-repl-test--eval "(bump 3)") "4"))
          (with-current-buffer "*gneiss-repl*"
            (should (derived-mode-p 'gneiss-repl-mode))
            (goto-char (point-max))
            (insert "(let [] (io-println \"repl output\") 42)")
            (comint-send-input)
            (should (string-match-p "repl output\n=> 42 : Int" (buffer-string)))
            (should (string-match-p "app\\[g[0-9]+\\]> " (buffer-string)))
            (goto-char (point-max))
            (insert "(define (repl-inc x) (+ x 1))")
            (comint-send-input)
            (should (string-match-p "=> published gen [0-9]+" (buffer-string)))
            (goto-char (point-min))
            (let ((prompts 0))
              (while (re-search-forward "app\\[g[0-9]+\\]> " nil t)
                (setq prompts (1+ prompts)))
              (should (= prompts 3))))
          (with-current-buffer "*gneiss-repl*"
            (gneiss-repl--input-sender process ",bind greeting \"two  spaces\"")
            (should (equal (gneiss-repl-test--eval "greeting") "\"two  spaces\""))
            (gneiss-repl--input-sender process ",release greeting")
            (should-not (gneiss-repl-request-sync 'list-roots)))
          (should (equal (gneiss-repl-test--eval "(repl-inc 41)") "42"))
          (let ((result (gneiss-repl-request-sync
                         'eval '((module . "app")
                                 (expr . "(let [] (io-println \"hello\") (io-eprintln \"warning\") 7)")))))
            (should (equal (gneiss-repl-test--field 'value result) "7"))
            (should (equal (gneiss-repl-test--field 'ty result) "Int"))
            (should (equal (gneiss-repl-test--field 'stdout result) "hello\n"))
            (should (equal (gneiss-repl-test--field 'stderr result) "warning\n")))
          (with-current-buffer "*gneiss-repl*"
            (goto-char (point-max))
            (insert "(+ \"x\" 1)")
            (comint-send-input)
            (search-backward "Error [TYPE MISMATCH]:")
            (should (eq (get-text-property (point) 'face) 'error))
            (let ((output (buffer-substring-no-properties (point) (point-max))))
              (should (string-match-p "Hint: .*str->int" output))
              (should-not (string-match-p "invalid-request\\|(span " output)))
            ;; Output from a source buffer must precede this unsent input.
            (goto-char (point-max)) (insert "pending"))
          (with-temp-buffer
            (gneiss-mode)
            (use-local-map gneiss-live-mode-map)
            (insert "(module consumer)\n(let [] (io-println \"one\") (io-eprintln \"two\") 7)")
            (should (equal (gneiss-repl-test--press-and-echo "C-c C-e") "=> 7 : Int"))
            (let ((binding (key-binding (kbd "C-c C-z"))))
              (should (eq binding #'gneiss-live-switch-to-repl))
              (call-interactively binding)))
          (with-current-buffer "*gneiss-repl*"
            (should (string-match-p "one\ntwo\nconsumer\\[g[0-9]+\\]> pending\\'" (buffer-string)))
            (delete-region (process-mark process) (point-max)))
          (with-temp-buffer
            (gneiss-mode) (insert "(module unpublished)")
            (gneiss-live-switch-to-repl)
            (should (equal (gneiss-repl--session-module gneiss-repl--session) "consumer")))
          (with-temp-buffer
            (gneiss-mode) (insert "(module unpublished)")
            (gneiss-live-switch-to-repl t)
            (should (equal (gneiss-repl--session-module gneiss-repl--session) "unpublished")))
          (with-current-buffer buffer (gneiss-live-switch-to-repl))
          ;; Inspect IDE metadata before changing source: spans must refer to
          ;; the exact UTF-8 bytes of the file that the server loaded.
          (let ((info (gneiss-repl-request-sync
                       'describe-symbol '((module . "app") (name . "bump")))))
            (should (equal (gneiss-repl-test--field 'canonical-name info) "app.bump"))
            (should (equal (gneiss-repl-test--field 'ty info) "Int -> Int"))
            (should (equal (gneiss-repl-test--field 'doc info) "Increment λ 😀"))
            (should (member "app.use" (gneiss-repl-test--field 'dependents info)))
            (should (member "consumer.call" (gneiss-repl-test--field 'dependents info))))
          (with-current-buffer buffer
            (goto-char (point-min))
            (search-forward "(+ x ")
            (let* ((offset (gneiss-live--byte-offset))
                   (info (gneiss-repl-request-sync
                          'type-at `((module . "app") (offset . ,offset)))))
              (should (> offset (1- (point))))
              (should (equal (gneiss-repl-test--field 'ty info) "Int"))
              (should (= (gneiss-repl-test--field
                          'start (gneiss-repl-test--field 'span info)) offset)))
            (goto-char (point-min))
            (search-forward "(bump")
            (let* ((capf (gneiss-live-completion-at-point))
                   (candidates (all-completions "bump" (nth 2 capf)))
                   (annotation (plist-get (nthcdr 3 capf) :annotation-function)))
              (should (member "bump" candidates))
              (should (string-match-p "Int" (funcall annotation "bump"))))
            (let* ((definitions (xref-backend-definitions 'gneiss-live "bump"))
                   (location (xref-item-location (car definitions))))
              (should (= (length definitions) 1))
              (should (equal (xref-file-location-file location) file))
              (should (= (xref-file-location-line location) 5)))
            (let ((references (xref-backend-references 'gneiss-live "bump")))
              (should (= (length references) 2))
              (should (member consumer
                              (mapcar (lambda (item)
                                        (xref-file-location-file (xref-item-location item)))
                                      references))))
            (gneiss-live-load-module)
            (goto-char (point-max))
            (search-backward "bump")
            (let (documentation)
              (gneiss-live-eldoc-function
               (lambda (text &rest _) (setq documentation text)))
              (gneiss-repl-test--wait (lambda () documentation) process)
              (should (string-match-p "app.bump.*Int" documentation))
              (should (string-match-p "Increment" documentation)))
            ;; Paired declaration extraction travels through the real command.
            (goto-char (point-min))
            (search-forward "(+ x 1)")
            (replace-match "(+ x 2)" t t)
            (backward-char 2)
            (gneiss-live-define-form)
            (should (equal (gneiss-repl-test--eval "(bump 3)") "5"))
            (goto-char (point-max))
            (insert "(define loaded 42)\n")
            (gneiss-live-load-module)
            (should (equal (gneiss-repl-test--eval "loaded") "42")))
          ;; Publishing from a source buffer must update the REPL prompt in
          ;; place rather than duplicating `app[gN]> app[gM]> ' on one line.
          (with-current-buffer "*gneiss-repl*"
            (should-not (string-match-p "\\[g[0-9]+\\]> [^\n]*\\[g[0-9]+\\]> " (buffer-string))))
          (with-current-buffer buffer (gneiss-live-describe-symbol "bump"))
          (with-current-buffer "*gneiss-doc*"
            (should (string-match-p "app.bump : Int -> Int" (buffer-string)))
            (should (string-match-p "Increment λ" (buffer-string))))
          ;; An incompatible edit must leave the old generation active until
          ;; the candidate's callers have been repaired and committed together.
          (with-current-buffer buffer
            (goto-char (point-min))
            (search-forward "(decl bump : Int -> Int)")
            (replace-match "(decl bump : Int -> String)" t t)
            (search-forward "(define (bump x) (+ x 2))")
            (replace-match "(define (bump x) (int->str x))" t t)
            (backward-char 2)
            (gneiss-live-define-form))
          (should (get-buffer "*gneiss-repair*"))
          (with-current-buffer "*gneiss-repair*"
            (should (derived-mode-p 'gneiss-repair-mode))
            (should (string-match-p "app.use" (buffer-string)))
            (should (string-match-p "Int -> Int  ->  Int -> String" (buffer-string)))
            (should (string-match-p (regexp-quote (concat file ":6:")) (buffer-string)))
            (should-not (string-match-p "expected-scheme\\|file-id" (buffer-string)))
            (goto-char (point-min))
            (gneiss-repair-next-item)
            (should (get-text-property (point) 'gneiss-repair-item))
            (let ((item (get-text-property (point) 'gneiss-repair-item)))
              (gneiss-repair-next-item)
              (gneiss-repair-previous-item)
              (should (equal item (get-text-property (point) 'gneiss-repair-item))))
            (gneiss-repair-visit-item))
          (with-current-buffer (window-buffer (selected-window))
            (should (equal buffer-file-name file))
            (should (= (line-number-at-pos) 6)))
          (with-current-buffer buffer
            (gneiss-live-repair-next))
          (with-current-buffer (window-buffer (selected-window))
            (should (equal buffer-file-name file))
            (should (= (line-number-at-pos) 6)))
          (should-not (get-buffer "*gneiss-repair-edit*"))
          (with-current-buffer buffer
            (should (string-match-p "Repair #.*left" (gneiss-live--lighter))))
          (should (equal (gneiss-repl-test--eval "(use 123)") "126"))
          (let* ((s gneiss-repl--session)
                 (id (gneiss-repl--session-candidate s))
                 (error (should-error
                         (gneiss-repl-request-sync
                          'repair-retry `((candidate . ,id)
                                          (expected-gen . ,(gneiss-repl--session-base-gen s))))
                         :type 'gneiss-repl-error))
                 (count (length (gneiss-repl-test--field 'conditions (nthcdr 3 error)))))
            (should (eq (cadr error) 'conditions-remain))
            (should (> count 0))
            (pop-to-buffer "*gneiss-repair*")
            (let ((inhibit-read-only t)) (erase-buffer) (insert "stale rendering"))
            (let ((window (selected-window))
                  (echo (gneiss-repl-test--press-and-echo "c")))
              (should (string-match-p (format "Cannot commit yet — %d condition" count) echo))
              (should-not (string-match-p "\n" echo))
              (should (eq window (selected-window)))
              (should (eq (window-buffer window) (get-buffer "*gneiss-repair*")))
              (should-not (string-match-p "stale rendering" (buffer-string)))
              (should (string-match-p (regexp-quote echo) (buffer-string)))
              (should (string-match-p "app.use" (buffer-string))))
            (should (string-match-p (format "Repair candidate #%s is still open" id)
                                    (gneiss-repl-test--press-and-echo "q")))
            (should-not (get-buffer-window "*gneiss-repair*" t))
            (should (equal (gneiss-repl-test--field 'open-candidates (gneiss-repl-request-sync 'status))
                           (list id)))
            (with-current-buffer buffer
              (should (eq (key-binding (kbd "C-c C-p s")) #'gneiss-repair-shelve))
              (should (eq (key-binding (kbd "C-c C-p k")) #'gneiss-repair-discard))
              (call-interactively (key-binding (kbd "C-c C-p C-p"))))
            (should (get-buffer-window "*gneiss-repair*" t))
            (should (equal (gneiss-repl--session-candidate s) id)))
          (with-current-buffer buffer
            (goto-char (point-min))
            (search-forward "(define (use x) (+ (bump x) 1))")
            (replace-match "(define (use x) (match (str->int (bump x)) [(Some n) n] [None 0]))" t t)
            (backward-char 2)
            (cl-letf (((symbol-function 'y-or-n-p) (lambda (&rest _) (ert-fail "Unexpected staging prompt"))))
              (call-interactively (key-binding (kbd "C-c C-c")))))
          (with-current-buffer "*gneiss-repair*"
            (should (string-match-p "READY TO COMMIT" (buffer-string))))
          (with-current-buffer buffer
            (should (string-match-p "READY" (gneiss-live--lighter))))
          ;; Establish a complete staged snapshot before another client edits it.
          (with-current-buffer buffer (gneiss-live-load-module))
          ;; A publication in another module makes the candidate stale; rebase is an
          ;; explicit action and must preserve the staged repaired caller.
          (gneiss-repl-request-sync 'define-form
                                   '((module . "consumer") (source . "(define sibling 99)")))
          (let ((error (should-error (gneiss-repair-retry) :type 'gneiss-repl-error)))
            (should (eq (cadr error) 'stale-generation))
            (should (< (gneiss-repl-test--field 'expected-gen (nthcdr 3 error))
                       (gneiss-repl-test--field 'gen (nthcdr 3 error)))))
          (gneiss-repair-rebase)
          (with-current-buffer buffer
            (call-interactively (key-binding (kbd "C-c C-p c"))))
          (should-not (get-buffer-window "*gneiss-repair*" t))
          (should-not (gneiss-repl--session-candidate gneiss-repl--session))
          (with-current-buffer buffer (should (equal (gneiss-live--lighter) " Gneiss-Live")))
          (should (equal (gneiss-repl-test--eval "sibling" "consumer") "99"))
          (should (equal (gneiss-repl-test--eval "(use 123)") "123"))
          (should (equal (gneiss-repl-test--eval "(call 123)" "consumer") "\"123\""))
          ;; Reverse the type change, and repair the caller entirely via g.
          (with-current-buffer buffer
            (goto-char (point-min))
            (search-forward "(decl bump : Int -> String)")
            (replace-match "(decl bump : Int -> Int)" t t)
            (search-forward "(define (bump x) (int->str x))")
            (replace-match "(define (bump x) (+ x 1))" t t)
            (backward-char)
            (should (eq (car (call-interactively (key-binding (kbd "C-c C-c")))) 'needs-repair))
            (search-forward "(match (str->int (bump x)) [(Some n) n] [None 0])")
            (replace-match "(+ (bump x) 1)" t t))
          ;; consumer is loaded but absent from the checklist.  Another file
          ;; in the project has never been loaded and must stay out of it.
          (setq consumer-buffer (find-file-noselect consumer))
          (with-current-buffer consumer-buffer
            (gneiss-mode)
            (goto-char (point-max))
            (insert "(define from-buffer 17)\n"))
          (with-temp-buffer
            (setq buffer-file-name (expand-file-name "unloaded.gneiss" directory))
            (gneiss-mode)
            (insert "(module unloaded)\n(define broken missing)\n")
            (with-current-buffer "*gneiss-repair*"
              (call-interactively (key-binding "g"))
              (should (string-match-p "READY TO COMMIT" (buffer-string)))))
          (with-current-buffer "*gneiss-repair*" (call-interactively (key-binding "c")))
          (should (equal (gneiss-repl-test--eval "(use 123)") "125"))
          (should (equal (gneiss-repl-test--eval "from-buffer" "consumer") "17"))
          (gneiss-repl-request-sync
           'eval '((module . "app") (expr . "(let [captured 9] (fn [x] (+ captured x)))")
                   (bind-root . "saved")))
          (let ((inspection (gneiss-repl-request-sync 'inspect-root '((root . "saved")))))
            (should (eq (gneiss-repl-test--field 'kind inspection) 'closure))
            (should (equal (gneiss-repl-test--field 'ty inspection) "Int -> Int"))
            (should (gneiss-repl-test--field 'captures inspection))
            (should (gneiss-repl-test--field 'retaining-paths inspection))
            (should (string-match-p "captured" (gneiss-repl-test--field 'source-excerpt inspection))))
          (gneiss-live-inspect-root "saved")
          (with-current-buffer "*gneiss-inspect*"
            (should (string-match-p "captured" (buffer-string)))
            (should (string-match-p "retaining-paths" (buffer-string))))
          (gneiss-repl-test--repair-roots)
          (let ((report (gneiss-live-gc-revisions)))
            (should (integerp (gneiss-repl-test--field 'revisions-freed report)))
            (should (integerp (gneiss-repl-test--field 'heap-freed report))))
          (gneiss-disconnect)
          (gneiss-repl-test--wait (lambda () (not (process-live-p process))) process)
          (should (= (process-exit-status process) 0)))
      (gneiss-repl-test--cleanup)
      (when (and process (process-live-p process)) (delete-process process))
      (dolist (edited (list buffer consumer-buffer))
        (when (buffer-live-p edited)
          (with-current-buffer edited (set-buffer-modified-p nil))
          (kill-buffer edited)))
      (delete-directory directory t))))

(defun gneiss-repl-test--repair-roots ()
  "Exercise staged root replacements, releases and candidate lifecycle."
  (gneiss-repl-request-sync 'define-form
                           '((module . "app") (source . "(define-type Box (Box Int))")))
  (dolist (root '("replace-me" "release-me"))
    (gneiss-repl-request-sync 'eval `((module . "app") (expr . "(Box 1)")
                                     (bind-root . ,root))))
  (let ((outcome (gneiss-repl-request-sync
                  'define-form '((module . "app")
                                 (source . "(define-type Box (Box Int String))")))))
    (should (eq (car outcome) 'needs-repair)))
  (with-current-buffer "*gneiss-repair*"
    (goto-char (point-min))
    (search-forward "root \"replace-me\"")
    (should (string-match-p (regexp-quote "Root(\"replace-me\")") (buffer-string)))
    (cl-letf (((symbol-function 'read-string) (lambda (&rest _) (ert-fail "Unexpected expression prompt"))))
      (call-interactively #'gneiss-repair-replace-root)))
  (with-current-buffer "*gneiss-replace-root: replace-me*"
    (should (derived-mode-p 'gneiss-mode))
    (should (string-match-p "; Replace root" (buffer-string)))
    (should (string-match-p (regexp-quote "(Box 1) : Box") (buffer-string)))
    (should (string-match-p (regexp-quote "; Field 1 (int): 1") (buffer-string)))
    (goto-char (point-max))
    (insert "(Box 42 \"updated\")")
    (call-interactively (key-binding (kbd "C-c C-c"))))
  (should-not (get-buffer "*gneiss-replace-root: replace-me*"))
  (with-current-buffer "*gneiss-repair*"
    (goto-char (point-min))
    (search-forward "root \"release-me\"")
    (cl-letf (((symbol-function 'completing-read) (lambda (&rest _) (ert-fail "Unexpected root prompt"))))
      (call-interactively (key-binding "x"))))
  ;; Staging has not changed either retained root in the active generation.
  (let ((old (gneiss-repl-request-sync 'inspect-root '((root . "replace-me")))))
    (should (= (length (gneiss-repl-test--field 'fields old)) 1)))
  (should (gneiss-repl-request-sync 'inspect-root '((root . "release-me"))))
  (gneiss-repair-retry)
  (let ((new (gneiss-repl-request-sync 'inspect-root '((root . "replace-me")))))
    (should (= (length (gneiss-repl-test--field 'fields new)) 2))
    (should (equal (gneiss-repl-test--field
                    'summary (car (gneiss-repl-test--field 'fields new))) "42")))
  (let ((roots (gneiss-repl-request-sync 'list-roots)))
    (should-not (member "release-me"
                        (mapcar (lambda (root) (gneiss-repl-test--field 'name (cdr root))) roots))))
  (dolist (action '(gneiss-repair-shelve gneiss-repair-discard))
    (let* ((outcome (gneiss-repl-request-sync
                     'define-form '((module . "app")
                                    (source . "(define-type Box (Box Int))"))))
           (candidate (gneiss-repl-test--field 'candidate (cdr outcome)))
           (expected (if (eq action 'gneiss-repair-shelve) 'shelved 'discarded)))
      (should (eq (car outcome) 'needs-repair))
      (funcall action)
      (should-not (gneiss-repl--session-candidate gneiss-repl--session))
      (should-not (get-buffer-window "*gneiss-repair*" t))
      (let ((status (gneiss-repl-request-sync 'candidate-status `((candidate . ,candidate)))))
        (should (eq (gneiss-repl-test--field 'status status) expected)))
      (if (eq expected 'shelved)
          (progn
            (should (equal (car (gneiss-repl--session-shelved-candidates gneiss-repl--session)) candidate))
            (with-temp-buffer
              (gneiss-mode)
              (insert "(module app)\n(define after-shelve 123)")
              (goto-char (point-max)) (backward-char)
              (cl-letf (((symbol-function 'y-or-n-p) (lambda (&rest _) (ert-fail "Unexpected shelve prompt"))))
                (should (eq (car (gneiss-live-define-form)) 'published))))
            (let ((status (gneiss-repl-request-sync 'candidate-status `((candidate . ,candidate)))))
              (should (eq (gneiss-repl-test--field 'status status) 'shelved)))
            (gneiss-repair-rebase)
            (should (equal (gneiss-repl--session-candidate gneiss-repl--session) candidate))
            (should-not (memq candidate (gneiss-repl--session-shelved-candidates gneiss-repl--session)))
            (gneiss-repair-discard))
        (should-not (memq candidate (gneiss-repl--session-shelved-candidates gneiss-repl--session)))))))


(ert-deftest gneiss-repl-tcp-connect-disconnect ()
  (should (file-executable-p gneiss-repl-test--binary))
  (let* ((directory (make-temp-file (format "gneiss-emacs-tcp-%s-" (emacs-pid)) t))
         (default-directory (file-name-as-directory directory))
         (output (generate-new-buffer " *gneiss-test-listener*"))
         listener stream)
    (unwind-protect
        (progn
          (setq listener
                (make-process :name "gneiss-test-listener" :buffer output
                              :command (list gneiss-repl-test--binary "serve" "--listen" "127.0.0.1:0")
                              :connection-type 'pipe :coding 'utf-8-unix :noquery t))
          (gneiss-repl-test--wait
           (lambda () (with-current-buffer output
                        (string-match-p "(server-ready (port [0-9]+))" (buffer-string))))
           listener)
          (let ((port (with-current-buffer output
                        (goto-char (point-min))
                        (cadr (assq 'port (cdr (read (current-buffer))))))))
            (gneiss-connect "127.0.0.1" port directory)
            (setq stream (gneiss-repl--session-process gneiss-repl--session))
            (should (equal (gneiss-repl-test--eval "(+ 20 22)" "user") "42"))
            (with-current-buffer "*gneiss-repl*"
              (gneiss-repl--input-sender stream ",quit"))
            (should-not (process-live-p stream))
            ;; Disconnecting a borrowed stream leaves its listener available.
            (should (process-live-p listener))
            (gneiss-connect "127.0.0.1" port directory)
            (with-current-buffer "*gneiss-repl*"
              (gneiss-repl--input-sender (gneiss-repl--session-process gneiss-repl--session)
                                         ",shutdown"))
            (gneiss-repl-test--wait (lambda () (not (process-live-p listener))) listener)
            (should (= (process-exit-status listener) 0))))
      (gneiss-repl-test--cleanup)
      (when (and listener (process-live-p listener)) (delete-process listener))
      (when (buffer-live-p output) (kill-buffer output))
      (delete-directory directory t))))

(ert-deftest gneiss-live-multi-form-region-and-direct-staging ()
  (let* ((directory (make-temp-file (format "gneiss-region-%s-" (emacs-pid)) t))
         (file (expand-file-name "app.gneiss" directory))
         (source "(module app)\n(decl f : Int -> Int)\n(define (f x) x)\n(decl g : Int -> Int)\n(define (g x) (+ (f x) 1))\n")
         (gneiss-executable gneiss-repl-test--binary)
         (gneiss-source-roots (list directory))
         (default-directory (file-name-as-directory directory))
         buffer)
    (unwind-protect
        (save-window-excursion
          (with-temp-file (expand-file-name "gneiss-project.sexp" directory)
            (insert "(project (name \"ert\"))"))
          (with-temp-file file (insert source))
          (setq buffer (find-file-noselect file))
          (with-current-buffer buffer (gneiss-mode) (gneiss-jack-in directory file))
          (cl-letf (((symbol-function 'y-or-n-p) (lambda (&rest _) (ert-fail "Unexpected staging prompt"))))
            (with-current-buffer buffer
              (let ((gen (gneiss-repl--session-generation gneiss-repl--session)))
                (erase-buffer)
                (insert "(module app)\n(decl f : Int -> String)\n(define (f x) (int->str x))\n(decl g : Int -> Int)\n(define (g x) (match (str->int (f x)) [(Some n) n] [None 0]))\n")
                (goto-char (point-min)) (forward-line)
                (let ((transient-mark-mode t))
                  (push-mark (point-max) t t)
                  (should (use-region-p))
                  ;; C-c C-r explicitly sends the marked multi-form region.
                  (should (eq (car (call-interactively (key-binding (kbd "C-c C-r")))) 'published))
                  (deactivate-mark))
                (should (= (gneiss-repl--session-generation gneiss-repl--session) (1+ gen))))
              (should (equal (gneiss-repl-test--eval "(g 123)") "123"))
              ;; C-c C-c ignores any active mark and sends only the defun at point.
              (goto-char (point-min))
              (search-forward "(define (f x) (int->str x))")
              (backward-char)
              (let ((transient-mark-mode t))
                (push-mark (point-min) t t)
                (should (equal (gneiss-live--form-source)
                               "(decl f : Int -> String)\n(define (f x) (int->str x))"))
                (deactivate-mark))
              ;; Change just f back to Int, leaving a broken caller in the candidate.
              (goto-char (point-min))
              (search-forward "(decl f : Int -> String)")
              (replace-match "(decl f : Int -> Int)" t t)
              (search-forward "(define (f x) (int->str x))")
              (replace-match "(define (f x) x)" t t)
              (backward-char)
              (should (eq (car (gneiss-live-define-form)) 'needs-repair))
              ;; Non-definition eval stays on the active generation.
              (goto-char (point-max)) (insert "(g 123)")
              (should (equal (gneiss-repl-test--field 'value (gneiss-live-eval-last-sexp)) "123"))
              (backward-sexp) (delete-region (point) (point-max))
              ;; Eval-last-sexp on a top-level definition stages directly.
              (goto-char (point-min))
              (search-forward "(define (g x) (match (str->int (f x)) [(Some n) n] [None 0]))")
              (replace-match "(define (g x) (+ (f x) 2))" t t)
              (should (eq (car (call-interactively (key-binding (kbd "C-x C-e")))) 'updated))
              (should-not (gneiss-repl--session-conditions gneiss-repl--session))
              ;; Whole-buffer staging shares the same open candidate.
              (goto-char (point-max)) (insert "\n(define staged 7)\n")
              (should (eq (car (call-interactively (key-binding (kbd "C-c C-k")))) 'updated))
              ;; A staged edit from another client survives an untouched open buffer.
              (gneiss-repair-define-form "app" "(define staged 40)")
              (call-interactively (key-binding (kbd "C-c C-p c")))
              (should (equal (gneiss-repl-test--eval "(g staged)") "42")))))
      (gneiss-repl-test--cleanup)
      (when (buffer-live-p buffer)
        (with-current-buffer buffer (set-buffer-modified-p nil)) (kill-buffer buffer))
      (delete-directory directory t))))

(ert-deftest gneiss-repair-source-navigation-unicode-and-fallback ()
  (let* ((directory (make-temp-file (format "gneiss-navigation-%s-" (emacs-pid)) t))
         (file (expand-file-name "app.gneiss" directory))
         (s (gneiss-repl--make-session :root directory))
         (fallback (generate-new-buffer " *gneiss-navigation-fallback*"))
         visited pulse)
    (unwind-protect
        (save-window-excursion
          (with-temp-file file (insert "(module app)\n; λ😀\n(define a 1)\n"))
          (with-current-buffer fallback (gneiss-mode) (insert "(module app)\n; λ😀\n(define a 1)\n"))
          (cl-letf (((symbol-function 'pulse-momentary-highlight-region)
                     (lambda (start end &rest _) (setq pulse (list start end)))))
            ;; An existing real path takes priority over an open module-name buffer.
            (gneiss-repair--visit s '(compile-error (location ((path "app.gneiss") (line 3) (col 9)
                                                              (span ((start 30) (end 31)))))))
            (setq visited (current-buffer))
            (should (equal buffer-file-name file))
            (should (= (line-number-at-pos) 3))
            (should (= (current-column) 8))
            (should (= (car pulse) (point)))
            (kill-buffer visited)
            ;; Module labels with no disk file resolve to the existing mode buffer.
            (gneiss-repair--visit s '(compile-error (location ((path "app") (line 3) (col 9)))))
            (should (eq (current-buffer) fallback))
            (should (= (line-number-at-pos) 3))
            ;; Byte-only navigation correctly skips multibyte characters.
            (gneiss-repair--visit s '(compile-error (location ((path "app"))) (span ((start 30) (end 31)))))
            (should (eq (current-buffer) fallback))
            (should (= (gneiss-live--byte-offset) 30))
            (should (equal pulse (list (point) (1+ (point)))))))
      (when (buffer-live-p visited) (kill-buffer visited))
      (when (buffer-live-p fallback) (kill-buffer fallback))
      (delete-directory directory t))))

(ert-deftest gneiss-repair-checklist-previous-from-detail-line ()
  (unwind-protect
      (save-window-excursion
        (let ((s (gneiss-repl--make-session :candidate 1 :base-gen 1)))
          (gneiss-repl--repair-buffer s '((conditions ((compile-error (message "first"))
                                                       (compile-error (message "second"))))))
          (with-current-buffer "*gneiss-repair*"
            (goto-char (point-min))
            (gneiss-repair-next-item)
            (let ((first (point)))
              (gneiss-repair-next-item)
              (forward-line)
              (gneiss-repair-previous-item)
              (should (= (point) first))))))
    (when-let* ((buffer (get-buffer "*gneiss-repair*"))) (kill-buffer buffer))))

(defmacro gneiss-repl-test--with-startup-project (&rest body)
  "Run BODY with a broken app buffer and a separate import root."
  (declare (indent 0) (debug t))
  `(let* ((directory (make-temp-file (format "gneiss-startup-%s-" (emacs-pid)) t))
          (file (expand-file-name "app.gneiss" directory))
          (imports (expand-file-name "imports" directory))
          (gneiss-executable gneiss-repl-test--binary)
          (gneiss-source-roots (list imports))
          (default-directory (file-name-as-directory directory))
          buffer)
     (unwind-protect
         (save-window-excursion
           (make-directory imports)
           (with-temp-file file (insert "(module app)\n(define answer missing)\n"))
           (with-temp-file (expand-file-name "helper.gneiss" imports)
             (insert "(module helper)\n(define answer 42)\n"))
           (setq buffer (find-file-noselect file))
           (with-current-buffer buffer (gneiss-mode))
           ,@body)
       (gneiss-repl-test--cleanup)
       (when (buffer-live-p buffer)
         (with-current-buffer buffer (set-buffer-modified-p nil))
         (kill-buffer buffer))
       (when-let* ((stderr (get-buffer "*gneiss-server-stderr*"))) (kill-buffer stderr))
       (delete-directory directory t))))

(ert-deftest gneiss-live-static-module-repair-and-qualified-queries ()
  (gneiss-repl-test--with-startup-project
    (with-current-buffer buffer
      (erase-buffer)
      (insert "(module app)\n"
              "(define-sig Ord (type T) (decl compare : T -> T -> Int))\n"
              "; Integer ordering.\n"
              "(define-struct IntOrd (type T = Int) (decl compare : T -> T -> Int) (define compare -))\n"
              "(define-functor (MakeMap [K : Ord])\n"
              "  (type Key = K.T) (define-type (Map v) Empty (Entry Key v))\n"
              "  ; Construct one entry.\n"
              "  (decl singleton : Key -> v -> Map v)\n"
              "  (define (singleton key value) (Entry key value)))\n"
              "(define-struct IntMap (MakeMap IntOrd))\n"
              "(define-sig MapSig (type Key) (type (Map v)) (decl singleton : Key -> v -> Map v))\n"
              "(define-struct OpaqueIntMap :seal (MapSig :where [Key Int]) IntMap)\n"
              "(decl make : Int -> IntMap.Map Bool) (define (make key) (IntMap.singleton key true))\n")
      (save-buffer))
    (gneiss-jack-in directory file)
    (should (equal (gneiss-repl-test--eval "(IntOrd.compare 3 1)") "2"))
    (gneiss-repl-request-sync 'eval '((module . "app") (expr . "(IntMap.singleton 1 true)") (bind-root . "m")))
    (with-current-buffer "*gneiss-repl*"
      (goto-char (point-max))
      (insert "IntMap.")
      (let* ((capf (gneiss-live-completion-at-point))
             (names (all-completions "IntMap." (nth 2 capf))))
        (should (member "IntMap.singleton" names))
        (should (member "IntMap.Empty" names)))
      (delete-region (process-mark (gneiss-repl--session-process gneiss-repl--session)) (point-max))
      (insert "OpaqueIntMap.")
      (let* ((capf (gneiss-live-completion-at-point))
             (names (all-completions "OpaqueIntMap." (nth 2 capf))))
        (should (member "OpaqueIntMap.singleton" names))
        (should-not (member "OpaqueIntMap.Empty" names))
        (should-not (member "OpaqueIntMap.Entry" names)))
      (insert "singleton")
      (let (shown done)
        (gneiss-live-eldoc-function (lambda (text) (setq shown text done t)))
        (gneiss-repl-test--wait (lambda () done))
        (should (string-match-p "OpaqueIntMap.Map" shown)))
      (delete-region (process-mark (gneiss-repl--session-process gneiss-repl--session)) (point-max))
      (insert "OpaqueIntMap.Empty")
      (let (shown done)
        (gneiss-live-eldoc-function (lambda (text) (setq shown text done t)))
        (gneiss-repl-test--wait (lambda () done))
        (should-not shown))
      (delete-region (process-mark (gneiss-repl--session-process gneiss-repl--session)) (point-max)))
    (with-current-buffer buffer
      (let* ((items (xref-backend-definitions 'gneiss-live "IntMap.singleton"))
             (location (xref-item-location (car items))))
        (should (= (length items) 1))
        (should (equal (xref-file-location-file location) file)))
      (let ((references (xref-backend-references 'gneiss-live "IntMap.singleton")))
        (should (= (length references) 1))
        (should (equal (xref-file-location-file (xref-item-location (car references))) file)))
      (goto-char (point-min))
      (search-forward "(Entry Key v)")
      (replace-match "(Entry Key v String)" t t)
      (search-forward "(Entry key value)")
      (replace-match "(Entry key value \"\")" t t)
      (backward-char 2)
      (should (eq (car (gneiss-live-define-form)) 'needs-repair)))
    (with-current-buffer "*gneiss-repair*"
      (should (string-match-p "m" (buffer-string)))
      (should (string-match-p "root \"m\"  changed type app.MakeMap(app.IntOrd).Map" (buffer-string))))
    (let* ((session gneiss-repl--session)
           (fields `((candidate . ,(gneiss-repl--session-candidate session))
                     (expected-gen . ,(gneiss-repl--session-base-gen session)))))
      (gneiss-repl-request-sync 'repair-replace-root
                                (append fields '((root . "m") (module . "app")
                                                 (expr . "(IntMap.singleton 2 false)"))))
      (gneiss-repl-request-sync 'repair-retry fields))
    (should (equal (gneiss-repl-test--eval
                    "(match m [IntMap.Empty 0] [(IntMap.Entry key value label) key])") "2"))
    (gneiss-live-inspect-root "m")
    (with-current-buffer "*gneiss-inspect*"
      (should (string-match-p "app.MakeMap(app.IntOrd)" (buffer-string))))))

(ert-deftest gneiss-inspect-pinned-and-following-closures ()
  (gneiss-repl-test--with-startup-project
    (gneiss-jack-in directory)
    (gneiss-repl-request-sync 'define-form
                              '((module . "user") (source . "(define (correct n x) (+ x n))")))
    (dolist (binding '(("pinned" "(correct 102)") ("wrapper" "(fn [x] (correct 102 x))")
                       ("fn_ref" "correct")))
      (gneiss-repl-request-sync 'eval `((bind-root . ,(car binding)) (expr . ,(cadr binding)))))
    (let (original)
      (dolist (phase '(current edited))
        (when (eq phase 'edited)
          (gneiss-repl-request-sync 'define-form
                                    '((module . "user") (source . "(define (correct n x) (- x n))"))))
        (let ((active (gneiss-repl-test--field 'revision (gneiss-live-inspect-root "fn_ref"))))
          (with-current-buffer "*gneiss-inspect*"
            (should (search-forward (format "user.correct follows the active generation (revision %s)." active))))
          (gneiss-live-inspect-root "pinned")
          (with-current-buffer "*gneiss-inspect*"
            (if (eq phase 'current)
                (progn (setq original active)
                       (should (search-forward (format "Current code for user.correct (active revision %s)." active))))
              (should-not (equal original active))
              (should (search-forward (format "Pinned to older revision %s of user.correct (active revision %s)."
                                              original active))))
            (should (search-forward "The closure body calls no live globals.")))
          (gneiss-live-inspect-root "wrapper")
          (with-current-buffer "*gneiss-inspect*"
            (should (search-forward "Anonymous closure."))
            (should (search-forward "Calls through the active generation: user.correct.")))))
      (dolist (root '("wrapper" "fn_ref"))
        (gneiss-repl-request-sync 'release-root `((root . ,root))))
      (gneiss-repl-request-sync 'undefine '((module . "user") (name . "correct")))
      (gneiss-live-inspect-root "pinned")
      (with-current-buffer "*gneiss-inspect*"
        (should (search-forward (format "Pinned to revision %s of removed definition user.correct." original)))))))

(ert-deftest gneiss-repair-root-draft-context ()
  (let ((session (gneiss-repl--make-session :candidate 1 :module "app"))
        (root "draft-context-test") (inspections 0) drafts)
    (unwind-protect
        (save-window-excursion
          (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () session))
                    ((symbol-function 'gneiss-repl-request-sync)
                     (lambda (op fields s)
                       (should (eq op 'inspect-root))
                       (should (equal fields `((root . ,root))))
                       (should (eq s session))
                       `((summary ,(number-to-string (cl-incf inspections))) (ty "Int")))))
            (dolist (change '(initial candidate module session))
              (pcase change
                ('candidate (setf (gneiss-repl--session-candidate session) 2))
                ('module (setf (gneiss-repl--session-module session) "other"))
                ('session (setq session (gneiss-repl--make-session :candidate 2 :module "other"))))
              (gneiss-repair-migrate-root root)
              (let ((fresh (current-buffer)))
                (push fresh drafts)
                (should (equal (buffer-name fresh) "*gneiss-migrate-root: draft-context-test*"))
                (should (string-match-p (format "%S: %d : Int" root inspections) (buffer-string)))
                (should-not (string-match-p "work in progress" (buffer-string)))
                (insert "work in progress")
                (let ((count inspections))
                  (gneiss-repair-migrate-root root)
                  (should (eq fresh (current-buffer)))
                  (should (= count inspections))
                  (should (string-match-p "work in progress" (buffer-string))))
                (when-let* ((previous (cadr drafts)))
                  (with-current-buffer previous
                    (should-not (equal (buffer-name previous) (buffer-name fresh)))
                    (should (string-match-p "work in progress" (buffer-string)))
                    (if (eq change 'module)
                        (should (equal (nth 1 (gneiss-repair--replacement-context)) "app"))
                      (should
                       (equal (should-error (gneiss-repair--replacement-context) :type 'user-error)
                              '(user-error "This replacement belongs to a different repair candidate"))))))))
            (should (= inspections 4))))
      (dolist (draft drafts) (kill-buffer draft)))))

(ert-deftest gneiss-repair-migrate-root-preview-stage-commit ()
  (gneiss-repl-test--with-startup-project
    (gneiss-jack-in directory)
    (gneiss-repl-request-sync 'define-form
                              '((module . "user") (source . "(define-record Box [n : Int])")))
    (gneiss-repl-request-sync 'eval '((expr . "(Box 42)") (bind-root . "b")))
    (should (eq (car (gneiss-repl-request-sync
                      'define-form '((module . "user") (source . "(define-record Box [n : Int] [label : String])"))))
                'needs-repair))
    (with-current-buffer "*gneiss-repair*"
      (should (string-match-p "m migrate root" (buffer-string)))
      (call-interactively (key-binding "m")))
    (with-current-buffer "*gneiss-migrate-root: b*"
      (should (derived-mode-p 'gneiss-mode))
      (goto-char (point-min))
      (should (search-forward "; Migrate root \"b\": (Box 42) : Box"))
      (should (search-forward "; Field 1 (int): 42"))
      (search-forward "; --- extract (active generation) ---")
      (forward-line 1) (insert "(box-n b)")
      (should (equal (gneiss-repl-test--press-and-echo "C-c C-p") "=> 42 : Int"))
      (search-forward "; --- construct (new generation; bound as: old) ---")
      (forward-line 1) (insert "(Box old \"migrated\")")
      (should (eq (key-binding (kbd "C-c C-k")) #'gneiss-repair--cancel-replacement))
      (call-interactively (key-binding (kbd "C-c C-c"))))
    (should-not (get-buffer "*gneiss-migrate-root: b*"))
    (should (equal (gneiss-repl-test--eval "b" "user") "(Box 42)"))
    (with-current-buffer "*gneiss-repair*"
      (should (string-match-p "READY TO COMMIT" (buffer-string)))
      (call-interactively (key-binding "c")))
    (should (equal (gneiss-repl-test--eval "b" "user") "(Box 42 \"migrated\")"))))

(defun gneiss-repl-test--assert-startup-repair (file)
  "Assert Candidate #1 has a clickable FILE location for the missing name."
  (should (= (gneiss-repl--session-candidate gneiss-repl--session) 1))
  (should (get-buffer-window "*gneiss-repair*" t))
  (with-current-buffer "*gneiss-repair*"
    (should (string-match-p (regexp-quote (concat file ":2:16")) (buffer-string)))
    (goto-char (point-min))
    (gneiss-repair-next-item)
    (let* ((item (get-text-property (point) 'gneiss-repair-item))
           (location (gneiss-repl--field 'location (cdr item))))
      (should (eq (car item) 'compile-error))
      (should (string-match-p "missing" (gneiss-repl--field 'message (cdr item))))
      (should (equal (gneiss-repl--field 'path location) file))
      (should (= (gneiss-repl--field 'line location) 2))
      (should (= (gneiss-repl--field 'col location) 16)))
    (gneiss-repair-visit-item))
  (with-current-buffer (window-buffer (selected-window))
    (should (equal buffer-file-name file))
    (should (looking-at "missing"))))

(ert-deftest gneiss-jack-in-manifest-default-entry-scope ()
  (gneiss-repl-test--with-startup-project
    (with-temp-file file
      (insert "(module app)\n(import gneiss.str as str)\n(define answer 42)\n"))
    (with-temp-file (expand-file-name "gneiss-project.sexp" directory)
      (insert "(project (name \"external\") (roots [\".\"]) (entry \"app.gneiss\"))"))
    (with-current-buffer buffer
      (revert-buffer t t)
      (let ((current-prefix-arg nil)) (call-interactively #'gneiss-jack-in)))
    (should (equal (gneiss-repl--session-module gneiss-repl--session) "app"))
    (should (equal (gneiss-repl-test--eval "answer" (gneiss-repl--session-module gneiss-repl--session)) "42"))
    (with-current-buffer "*gneiss-repl*"
      (should (string-match-p (regexp-quote "app[g1]> ") (buffer-string))))))

(ert-deftest gneiss-jack-in-clean-user-and-on-demand-buffer-loading ()
  (gneiss-repl-test--with-startup-project
    (with-current-buffer (get-buffer-create "*gneiss-server-stderr*") (insert "stale stderr"))
    (with-current-buffer buffer
      (let ((current-prefix-arg nil)) (call-interactively #'gneiss-jack-in)))
    (should (equal (gneiss-repl--session-module gneiss-repl--session) "user"))
    (with-current-buffer "*gneiss-repl*"
      (should (string-match-p (regexp-quote "user[g1]> ") (buffer-string))))
    (with-current-buffer "*gneiss-server-stderr*" (should (= (buffer-size) 0)))
    (with-current-buffer buffer
      (goto-char (point-max)) (backward-char 2)
      (should (equal (gneiss-repl-test--press-and-echo "C-c C-c") "Error: unknown module app"))
      (let ((err (should-error (gneiss-live-define-form) :type 'gneiss-repl-error)))
        (should (equal (cdr err) '(unknown-module "unknown module app"))))
      (should (= (gneiss-repl--session-generation gneiss-repl--session) 1))
      (should-not (gneiss-repl--session-candidate gneiss-repl--session))
      (erase-buffer)
      (insert "(module app)\n(import helper)\n(define answer helper.answer)\n")
      (should (eq (car (call-interactively (key-binding (kbd "C-c C-k")))) 'published)))
    (should (equal (gneiss-repl-test--eval "answer") "42"))
    (should (equal (gneiss-repl--session-module gneiss-repl--session) "app"))
    (dolist (key '("C-c C-k" "C-c C-c"))
      (with-current-buffer buffer
        (goto-char (point-min))
        (re-search-forward "^(define answer .*)")
        (replace-match "(define answer missing)" t t)
        (backward-char)
        (let* ((result (call-interactively (key-binding (kbd key))))
               (id (gneiss-repl-test--field 'candidate (cdr result))))
          (should (eq (car result) 'compile-errors))
          (should (eq (gneiss-repl-test--field 'status (gneiss-repl-request-sync
                                                        'candidate-status `((candidate . ,id))))
                      'discarded)))
        (should (equal (gneiss-live--lighter) " Gneiss-Live")))
      (should-not (gneiss-repl--session-candidate gneiss-repl--session))
      (should-not (gneiss-repl-test--field 'open-candidates (gneiss-repl-request-sync 'status)))
      (should-not (get-buffer-window "*gneiss-repair*" t))
      (select-window (get-buffer-window "*gneiss-errors*" t))
      (should (derived-mode-p 'gneiss-errors-mode))
      (should (string-match-p "unknown value `missing`" (buffer-string)))
      (goto-char (point-min))
      (search-forward (concat file ":3:16"))
      (backward-char)
      (call-interactively (key-binding (kbd "RET")))
      (should (eq (current-buffer) buffer))
      (should (looking-at "missing"))
      ;; Exercise explicit quit once, then publication with errors still visible.
      (when (equal key "C-c C-k")
        (pop-to-buffer "*gneiss-errors*")
        (call-interactively (key-binding "q"))
        (should-not (get-buffer-window "*gneiss-errors*" t)))
      (with-current-buffer buffer
        (search-forward "missing")
        (replace-match (if (equal key "C-c C-k") "(+ helper.answer 1)" "(+ helper.answer 2)") t t)
        (should (eq (car (call-interactively (key-binding (kbd "C-c C-k")))) 'published)))
      (should-not (get-buffer-window "*gneiss-errors*" t))
      (should (equal (gneiss-repl-test--eval "answer") (if (equal key "C-c C-k") "43" "44"))))))

(ert-deftest gneiss-jack-in-broken-explicit-and-prefix-entry ()
  (gneiss-repl-test--with-startup-project
    (dolist (prefix '(nil t))
      (with-current-buffer buffer
        (if prefix
            (let ((current-prefix-arg '(4))) (call-interactively #'gneiss-jack-in))
          (gneiss-jack-in directory file)))
      (should (= (gneiss-repl--session-generation gneiss-repl--session) 1))
      (gneiss-repl-test--assert-startup-repair file)
      (when prefix
        (let ((s gneiss-repl--session))
          ;; R explicitly restores the unchanged file over a staged server fix.
          (gneiss-repl-request-sync
           'repair-edit `((candidate . ,(gneiss-repl--session-candidate s))
                          (expected-gen . ,(gneiss-repl--session-base-gen s))
                          (edits . ((,file "(module app)\n(define answer 1)\n")))))
          (should-not (gneiss-repl--session-conditions s))
          (with-current-buffer "*gneiss-repair*"
            (call-interactively (key-binding "R")))
          (should (eq (caar (gneiss-repl--session-conditions s)) 'compile-error))
          (with-current-buffer buffer
            (goto-char (point-min)) (search-forward "missing") (replace-match "42" t t))
          ;; Commit directly, without saving, staging the form, or rechecking.
          (with-current-buffer "*gneiss-repair*" (call-interactively (key-binding "c")))
          (should-not (gneiss-repl--session-candidate s))
          (should-not (get-buffer-window "*gneiss-repair*" t))
          (should (equal (gneiss-repl-test--eval "answer") "42"))))
      (gneiss-repl-test--cleanup))))

(ert-deftest gneiss-jack-in-missing-entry-displays-stderr ()
  (gneiss-repl-test--with-startup-project
    (let ((missing (expand-file-name "nonexistent.gneiss" directory)))
      (with-current-buffer (get-buffer-create "*gneiss-server-stderr*") (insert "stale stderr"))
      (with-current-buffer buffer
        (let ((error (should-error (gneiss-jack-in directory missing))))
          (should (string-match-p "nonexistent.gneiss" (error-message-string error)))
          (should-not (string-match-p "stale stderr" (error-message-string error)))))
      (should (get-buffer-window "*gneiss-server-stderr*" t))
      (with-current-buffer "*gneiss-server-stderr*"
        (should (string-match-p "nonexistent.gneiss" (buffer-string)))
        (should-not (string-match-p "stale stderr" (buffer-string)))))))

(ert-deftest gneiss-live-form-eof-boundaries ()
  (dolist (source '("" "   " "; comment" "(define a 1)\n  " "(define a 1)\n; comment"))
    (with-temp-buffer
      (gneiss-mode) (insert source)
      (should (equal (cadr (should-error (gneiss-live--form-source) :type 'user-error))
                     "No complete top-level form at point"))))
  (with-temp-buffer
    (gneiss-mode) (insert "(define a 1)") (backward-char)
    (should (equal (gneiss-live--form-source) "(define a 1)"))))

(ert-deftest gneiss-repl-wire-lossless-roundtrip ()
  (dolist (value (list (concat (string 0) "123") (string 0) "\n\r\t\"\\" "λ😀"))
    (should (equal (gneiss-repl--decode (gneiss-repl--encode value)) value)))
  (should (equal (gneiss-repl--decode "\"\\0123\"") (concat (string 0) "123")))
  (should (equal (gneiss-repl--decode "\"\\u{3bb}\\u{1f600}\"") "λ😀"))
  (let ((wire '(res 3 (ok ((value "\000123") (number -42))))))
    (should (equal (gneiss-repl--decode (gneiss-repl--encode wire)) wire)))
  (dolist (wire '("\"\\7\"" "\"\\u{d800}\"" "(res" "() trailing"))
    (should (string-match-p "Invalid Gneiss wire form"
                            (error-message-string (should-error (gneiss-repl--decode wire)))))))

(ert-deftest gneiss-live-partial-and-failed-publication-stay-unsynced ()
  (let ((s (gneiss-repl--make-session :root temporary-file-directory
                                       :module-list '(("app" . nil)))))
    (with-temp-buffer
      (gneiss-mode) (setq default-directory temporary-file-directory)
      (insert "(module app)\n(define a 1)\n(define b 2)")
      (setq gneiss-repl--last-synced-tick (buffer-chars-modified-tick))
      (goto-char (point-min)) (search-forward "a 1") (replace-match "a 3")
      (search-forward "b 2") (replace-match "b 4")
      (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () s))
                ((symbol-function 'gneiss-repl--publish) (lambda (&rest _) '(published (gen 2))))
                ((symbol-function 'gneiss-repl--refresh-prompt) #'ignore))
        (gneiss-live--send-definition "(define a 3)" nil)
        (should (assq (current-buffer) (gneiss-repair--open-sources s nil)))
        (cl-letf (((symbol-function 'gneiss-repl--publish) (lambda (&rest _) '(compile-errors (conditions ((compile-error (message "Expected Int"))))))))
          (gneiss-live-load-module)
          (should (assq (current-buffer) (gneiss-repair--open-sources s nil))))
        (gneiss-live-load-module)
        (should-not (assq (current-buffer) (gneiss-repair--open-sources s nil)))
        (insert "\n")
        (should (assq (current-buffer) (gneiss-repair--open-sources s nil)))))))

(ert-deftest gneiss-live-eldoc-local-priority-and-stale-offset ()
  (with-temp-buffer
    (gneiss-mode) (insert "(module app)\n(define x 1)\n(decl f : Bool -> Bool)\n(define (f x) x)")
    (backward-char 2)
    (setq gneiss-repl--last-synced-tick (buffer-chars-modified-tick))
    (let ((s (gneiss-repl--make-session)) calls result)
      (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () s))
                ((symbol-function 'gneiss-repl-request)
                 (lambda (op _fields cb &optional _s)
                   (push op calls)
                   (funcall cb (if (eq op 'type-at) '(ok ((ty "Bool") (symbol nil)))
                                 '(ok ((ty "Int") (canonical-name "app.x"))))))))
        (gneiss-live-eldoc-function (lambda (text) (setq result text)))
        (should (equal result "Bool"))
        (should (equal calls '(type-at)))
        (insert " ") (setq calls nil result nil)
        (gneiss-live-eldoc-function (lambda (text) (setq result text)))
        (should-not calls) (should-not result)))))

(ert-deftest gneiss-repair-sibling-source-membership ()
  (with-temp-buffer
    (gneiss-mode) (insert "(module dep)")
    (setq buffer-file-name "/tmp/sibling/dep.gneiss")
    (should (equal (gneiss-repair--buffer-key "/tmp/project/"
                      '(("dep" . "/tmp/sibling/dep.gneiss"))) "/tmp/sibling/dep.gneiss"))
    (should-not (gneiss-repair--buffer-key "/tmp/project/" '(("dep" . nil))))
    (let ((s (gneiss-repl--make-session :root "/tmp/project/" :candidate 3
                                       :module-list '(("dep" . "/tmp/sibling/dep.gneiss")))))
      (should (assq (current-buffer) (gneiss-repair--open-sources s nil)))
      (setq gneiss-repl--staged-session s
            gneiss-repl--staged-sync (cons 3 (buffer-chars-modified-tick)))
      ;; Sibling files need not attach to the ancestor's live minor mode.
      (should-not gneiss-repl--buffer-session)
      (gneiss-repl--observe s '(committed (candidate 3)))
      (should-not (assq (current-buffer) (gneiss-repair--open-sources s nil)))
      (insert "\n")
      (should (assq (current-buffer) (gneiss-repair--open-sources s nil))))))

(ert-deftest gneiss-repl-mutation-timeout-reconciles ()
  (let* ((process (make-pipe-process :name "gneiss-timeout-test" :noquery t))
         (s (gneiss-repl--make-session :process process))
         (gneiss-repl-request-timeout 0) requests)
    (unwind-protect
        (cl-letf (((symbol-function 'process-send-string)
                   (lambda (_process text)
                     (let* ((request (gneiss-repl--decode text)) (id (nth 1 request))
                            (op (nth 2 request)))
                       (push op requests)
                       (unless (eq op 'define-form)
                         (funcall (gethash id (gneiss-repl--session-pending s))
                                  (pcase op
                                    ('status '(ok ((gen 7) (open-candidates (9)))))
                                    ('candidate-status '(ok ((candidate 9) (base-gen 7) (conditions ()))))
                                    (_ '(ok ()))))))))
                  ((symbol-function 'gneiss-repl--refresh-prompt) #'ignore)
                  ((symbol-function 'gneiss-repl--repair-buffer) #'ignore))
          (should (eq (cadr (should-error (gneiss-repl-request-sync 'define-form nil s)
                                         :type 'gneiss-repl-error)) 'timeout))
          (should (gneiss-repl--session-needs-reconciliation s))
          (gneiss-repl-request-sync 'list-roots nil s)
          (should (equal (reverse requests) '(define-form interrupt status candidate-status list-roots)))
          (should (= (gneiss-repl--session-generation s) 7))
          (should (= (gneiss-repl--session-candidate s) 9))
          (should (= (gneiss-repl--session-base-gen s) 7))
          (should-not (gneiss-repl--session-needs-reconciliation s)))
      (delete-process process))))

(ert-deftest gneiss-live-format-unsaved-buffer-and-diagnostic ()
  (let ((process-environment (cons "GNEISS_NO_CACHE=1" process-environment)))
    (gneiss-repl-test--with-startup-project
      (gneiss-jack-in directory)
      (with-current-buffer buffer
        (erase-buffer)
        (insert "(define   answer 42)\n")
        (goto-char (point-min))
        (search-forward "answer")
        (let ((marker (copy-marker (point)))
              (saved (with-temp-buffer (insert-file-contents file) (buffer-string))))
          (cl-letf (((symbol-function 'save-buffer)
                     (lambda (&rest _) (ert-fail "Live formatting must not save"))))
            (gneiss-format-buffer)
            (should (equal (buffer-string) "(define answer 42)\n"))
            (should (buffer-modified-p))
            (should (= (point) marker))
            (should (equal (buffer-substring (- marker 6) marker) "answer"))
            (should (equal saved (with-temp-buffer (insert-file-contents file) (buffer-string)))))
          (set-marker marker nil))
        (erase-buffer)
        (insert "(define answer 42]\n")
        (dolist (modified '(nil t))
          (set-buffer-modified-p modified)
          (let ((original (buffer-string))
                (tick (buffer-chars-modified-tick))
                (error (should-error (gneiss-format-buffer) :type 'user-error)))
            (should (string-match-p "mismatch" (error-message-string error)))
            (should (equal original (buffer-string)))
            (should (= tick (buffer-chars-modified-tick)))
            (should (eq modified (buffer-modified-p)))))
        (should (gneiss-repl-request-sync 'status))))))

(ert-deftest gneiss-repl-completion-and-eldoc ()
  (let* ((process (make-pipe-process :name "gneiss-repl-capf-test" :noquery t))
         (s (gneiss-repl--make-session :process process :module "app" :generation 3
                                       :module-list '(("app" . nil) ("helper" . nil))
                                       :module-list-generation 3))
         (completion-calls 0))
    (unwind-protect
        (with-temp-buffer
          (gneiss-repl-mode)
          (setq gneiss-repl--buffer-session s)
          (set-process-buffer process (current-buffer))
          (should (memq #'gneiss-live-completion-at-point completion-at-point-functions))
          (should (memq #'gneiss-live-eldoc-function eldoc-documentation-functions))
          (should (memq #'gneiss-live--xref-backend xref-backend-functions))
          ;; Earlier scrollback containing (module wrong) must not override REPL module.
          (insert "(module wrong)\napp[g3]> ")
          (set-marker (process-mark process) (point))
          (should (equal (gneiss-live--module) "app"))
          (cl-letf (((symbol-function 'gneiss-repl-request-sync)
                     (lambda (op fields &optional _session)
                       (pcase op
                         ('completions
                          (cl-incf completion-calls)
                          (should (equal (alist-get 'module fields) "app"))
                          (should (equal (alist-get 'prefix fields) ""))
                          '((completion (kind function) (label "vec-map") (detail "(a -> b) -> [a] -> [b]") (doc "Map over vector."))
                            (completion (kind value) (label "app-val") (detail "Int") (doc nil))))
                         ('list-roots
                          '((root (name "my-root") (ty "String"))))
                         (_ (ert-fail (format "Unexpected sync op %S" op))))))
                    ((symbol-function 'gneiss-repl-request)
                     (lambda (op fields cb &optional _session)
                       (should (eq op 'describe-symbol))
                       (should (equal (alist-get 'module fields) "app"))
                       (funcall cb '(ok ((canonical-name "app.app-val") (ty "Int") (doc "Doc line")))))))
            ;; Symbol + root + keyword completion clamped to process-mark.
            (insert "(vec")
            (let* ((capf (gneiss-live-completion-at-point))
                   (start (nth 0 capf))
                   (end (nth 1 capf))
                   (table (nth 2 capf)))
              (should capf)
              (should (= start (1+ (marker-position (process-mark process)))))
              (should (= end (point)))
              (should (member "vec-map" (all-completions "" table)))
              (should (member "my-root" (all-completions "" table)))
              (should (member "define" (all-completions "" table)))
              (should (eq (plist-get (nthcdr 3 capf) :exclusive) 'no))
              ;; Second call in the same generation hits cache without another RPC.
              (should (gneiss-live-completion-at-point))
              (should (= completion-calls 1)))
            ;; Inside a string or comment returns nil cleanly.
            (delete-region (process-mark process) (point-max))
            (insert "\"vec")
            (should-not (gneiss-live-completion-at-point))
            ;; Comma meta-command, module, and root completion.
            (delete-region (process-mark process) (point-max))
            (insert ",st")
            (let ((capf (gneiss-live-completion-at-point)))
              (should (member ",status" (nth 2 capf)))
              (should (= (nth 0 capf) (marker-position (process-mark process)))))
            (delete-region (process-mark process) (point-max))
            (insert ",module he")
            (let ((capf (gneiss-live-completion-at-point)))
              (should (member "helper" (nth 2 capf))))
            (delete-region (process-mark process) (point-max))
            (insert ",inspect my")
            (let ((capf (gneiss-live-completion-at-point)))
              (should (member "my-root" (nth 2 capf))))
            ;; REPL Eldoc resolves symbol at prompt.
            (delete-region (process-mark process) (point-max))
            (insert "app-val")
            (let (shown)
              (gneiss-live-eldoc-function (lambda (doc &rest _) (setq shown doc)))
              (should (equal shown "app.app-val : Int — Doc line")))))
      (delete-process process))))

(ert-deftest gneiss-repl-qualified-completion-keeps-exact-namespace ()
  (let* ((process (make-pipe-process :name "gneiss-qualified-capf-test" :noquery t))
         (session (gneiss-repl--make-session :process process :module "app")))
    (unwind-protect
        (with-temp-buffer
          (gneiss-repl-mode)
          (setq gneiss-repl--buffer-session session)
          (set-process-buffer process (current-buffer))
          (set-marker (process-mark process) (point-min))
          (cl-letf (((symbol-function 'gneiss-live--completion-table)
                     (lambda (&rest _)
                       '(("str.len") ("str.trim") ("str.target.foo") ("str.test.foo")
                         ("str-byte-len") ("str=") ("other.str.len") ("gneiss.str.len")))))
            (insert "str")
            (let* ((capf (gneiss-live-completion-at-point))
                   (table (nth 2 capf))
                   (completion-category-defaults nil)
                   (completion-category-overrides nil))
              ;; The same table must track edits even when flex enumerates "".
              (insert ".")
              (dolist (style '(basic partial-completion flex))
                (let* ((completion-styles (list style))
                       (matches (completion-all-completions "str." table nil 4)))
                  (should matches)
                  (setcdr (last matches) nil)
                  (should (equal (sort (mapcar #'substring-no-properties matches) #'string<)
                                 '("str.len" "str.target.foo" "str.test.foo" "str.trim")))))
              (should (equal (all-completions "str." table)
                             '("str.len" "str.trim" "str.target.foo" "str.test.foo")))
              (should (equal (try-completion "str.l" table) "str.len"))
              (should (test-completion "str.len" table))
              (should-not (test-completion "other.str.len" table))
              (delete-char -1)
              (should (member "str-byte-len" (all-completions "str" table)))
              (should (equal (try-completion "str-b" table) "str-byte-len"))
              (should (test-completion "str-byte-len" table))
              ;; A query suffix after point must not become a fixed namespace.
              (insert ".t.foo")
              (backward-char 4)
              (let ((middle-capf (gneiss-live-completion-at-point)))
                (should (= (nth 1 middle-capf) (point-max)))
                (dolist (style '(basic partial-completion flex))
                  (let* ((completion-styles (list style))
                         (matches (completion-all-completions
                                   "str.t.foo" (nth 2 middle-capf) nil 5)))
                    (should matches)
                    (setcdr (last matches) nil)
                    (should (equal (sort (mapcar #'substring-no-properties matches) #'string<)
                                   '("str.target.foo" "str.test.foo"))))))
              (delete-region (point-min) (point-max))
              (insert "gneiss.str.")
              (should (equal (all-completions "" table) '("gneiss.str.len")))
              (should (equal (try-completion "gneiss.str." table) "gneiss.str.len"))
              (should (test-completion "gneiss.str.len" table))
              (dolist (style '(basic partial-completion flex))
                (let* ((completion-styles (list style))
                       (matches (completion-all-completions "gneiss.str." table nil 11)))
                  (should matches)
                  (setcdr (last matches) nil)
                  (should (equal (mapcar #'substring-no-properties matches) '("gneiss.str.len")))))
              ;; Direct calls outside the captured buffer use the query namespace.
              (with-temp-buffer
                (should (equal (all-completions "gneiss.str." table) '("gneiss.str.len")))
                (should (test-completion "str-byte-len" table))))))
      (delete-process process))))

(ert-deftest gneiss-repl-static-module-path-bounds-and-info ()
  (let* ((process (make-pipe-process :name "gneiss-module-capf-test" :noquery t))
         (session (gneiss-repl--make-session :process process :module "app")))
    (unwind-protect
        (with-temp-buffer
          (gneiss-repl-mode)
          (setq gneiss-repl--buffer-session session)
          (set-process-buffer process (current-buffer))
          (set-marker (process-mark process) (point-min))
          (cl-letf (((symbol-function 'gneiss-live--completion-table)
                     (lambda (&rest _)
                       '(("IntMap.empty") ("IntMap.Empty") ("IntMap.Map")
                         ("OpaqueIntMap.empty") ("OpaqueIntMap.Map")
                         ("ordered.IntOrd.compare") ("Outer.Inner")
                         ("Outer.Inner.compare") ("Outer.Inner.Deep.compare")
                         ("other.IntMap.empty")))))
            (dolist (case '(("IntMap." "IntMap.empty" "IntMap.Empty" "IntMap.Map")
                            ("IntMap.e" "IntMap.empty")
                            ("OpaqueIntMap." "OpaqueIntMap.empty" "OpaqueIntMap.Map")
                            ("ordered.IntOrd.c" "ordered.IntOrd.compare")
                            ("Outer." "Outer.Inner")
                            ("Outer.Inner." "Outer.Inner.compare")))
              (erase-buffer)
              (insert "(" (car case))
              (let* ((capf (gneiss-live-completion-at-point))
                     (table (nth 2 capf)))
                (should (= (nth 0 capf) 2))
                (should (= (nth 1 capf) (point-max)))
                (should (equal (all-completions (car case) table) (cdr case)))))
            (erase-buffer)
            (insert "(ordered.IntOrd.compare)")
            (backward-char 4)
            (let ((capf (gneiss-live-completion-at-point)))
              (should (= (nth 0 capf) 2))
              (should (= (nth 1 capf) (1- (point-max)))))
            (should (equal (xref-backend-identifier-at-point 'gneiss-live)
                           "ordered.IntOrd.compare"))
            (let (shown requested)
              (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () session))
                        ((symbol-function 'gneiss-repl-request)
                         (lambda (op fields callback &optional _session)
                           (setq requested (list op fields))
                           (funcall callback
                                    '(ok ((canonical-name "app.ordered.IntOrd.compare")
                                          (ty "Int -> Int -> Int")
                                          (doc "Compare integer keys.")))))))
                (gneiss-live-eldoc-function (lambda (text) (setq shown text))))
              (should (eq (car requested) 'describe-symbol))
              (should (equal (cdr (assq 'name (cadr requested))) "ordered.IntOrd.compare"))
              (should (equal shown "app.ordered.IntOrd.compare : Int -> Int -> Int — Compare integer keys.")))))
      (delete-process process))))

(ert-deftest gneiss-repair-buffer-focuses-window-and-first-item ()
  (unwind-protect
      (save-window-excursion
        (let ((s (gneiss-repl--make-session :candidate 1 :base-gen 1))
              (origin (generate-new-buffer "*gneiss-origin*")))
          (unwind-protect
              (progn
                (switch-to-buffer origin)
                (gneiss-repl--repair-buffer
                 s '((conditions ((compile-error (location ((path "day03.gneiss") (line 2) (col 1)))
                                                 (message "broken"))))))
                (should (equal (buffer-name (window-buffer (selected-window))) "*gneiss-repair*"))
                (should (equal (buffer-name (current-buffer)) "*gneiss-repair*"))
                (should (get-text-property (point) 'gneiss-repair-item)))
            (when (buffer-live-p origin) (kill-buffer origin)))))
    (gneiss-repl-test--cleanup)))

(ert-deftest gneiss-repair-ignores-unrelated-project-modules ()
  (let* ((root "/tmp/aoc-project/")
         (util-path "/tmp/aoc-project/util.gneiss")
         (day02-path "/tmp/aoc-project/day02.gneiss")
         (day03-path "/tmp/aoc-project/day03.gneiss")
         (consumer-path "/tmp/aoc-project/consumer.gneiss")
         (s (gneiss-repl--make-session
             :root root :candidate 1 :base-gen 4 :generation 4
             :module-list `(("util" . ,util-path)
                            ("day02" . ,day02-path)
                            ("day03" . ,day03-path)
                            ("consumer" . ,consumer-path))
             :repair-sources-candidate 1
             :repair-sources `((,day03-path . ,day03-path))))
         (util-buf (generate-new-buffer "util.gneiss"))
         (day02-buf (generate-new-buffer "day02.gneiss"))
         (day03-buf (generate-new-buffer "day03.gneiss"))
         (consumer-buf (generate-new-buffer "consumer.gneiss"))
         requests)
    (unwind-protect
        (progn
          (with-current-buffer util-buf
            (gneiss-mode)
            (setq buffer-file-name util-path)
            (insert "(module util)\n(define helper 1)\n"))
          (with-current-buffer day02-buf
            (gneiss-mode)
            (setq buffer-file-name day02-path)
            (insert "(module day02)\n(import util)\n(define x broken)\n"))
          (with-current-buffer day03-buf
            (gneiss-mode)
            (setq buffer-file-name day03-path)
            (insert "(module day03)\n(import util)\n(define y util.helper)\n"))
          (with-current-buffer consumer-buf
            (gneiss-mode)
            (setq buffer-file-name consumer-path)
            (insert "(module consumer)\n(import day03)\n(define z day03.y)\n"))
          ;; Unrelated dirty day02 must NOT be pulled into day03's candidate sync,
          ;; while day03, its dependency util, and its dependent consumer ARE synced.
          (let ((synced (mapcar #'car (gneiss-repair--open-sources s nil))))
            (should (memq util-buf synced))
            (should (memq day03-buf synced))
            (should (memq consumer-buf synced))
            (should-not (memq day02-buf synced)))
          ;; Loading unrelated day02 publishes directly; util/day03/consumer stage in candidate.
          (cl-letf (((symbol-function 'gneiss-repl--current) (lambda () s))
                    ((symbol-function 'gneiss-repl--publish)
                     (lambda (_session op _fields)
                       (push op requests)
                       '(published (gen 5))))
                    ((symbol-function 'gneiss-repair--request)
                     (lambda (op _fields)
                       (push op requests)
                       '(updated (candidate 1)))))
            (with-current-buffer day02-buf (gneiss-live-load-module))
            (with-current-buffer util-buf (gneiss-live-load-module))
            (with-current-buffer day03-buf (gneiss-live-load-module))
            (with-current-buffer consumer-buf (gneiss-live-load-module))
            (should (equal (reverse requests)
                           '(load-module repair-edit repair-edit repair-edit)))))
      (dolist (b (list util-buf day02-buf day03-buf consumer-buf))
        (when (buffer-live-p b)
          (with-current-buffer b (set-buffer-modified-p nil))
          (kill-buffer b))))))

(ert-deftest gneiss-repl-eval-timeout-is-separate-from-request-timeout ()
  (let ((session (gneiss-repl--make-session))
        (gneiss-repl-request-timeout 0)
        (gneiss-repl-eval-timeout nil))
    (cl-letf (((symbol-function 'gneiss-repl-request)
               (lambda (_op _fields callback &optional _session)
                 (funcall callback '(ok ((value "42") (ty "Int"))))
                 1)))
      (should (equal (gneiss-repl-request-sync 'eval '((expr . "42")) session)
                     '((value "42") (ty "Int")))))
    (let ((gneiss-repl-eval-timeout 0))
      (cl-letf (((symbol-function 'gneiss-repl-request)
                 (lambda (_op _fields callback &optional _session)
                   (puthash 1 callback (gneiss-repl--session-pending session))
                   1)))
        (let ((error (should-error (gneiss-repl-request-sync 'eval '((expr . "42")) session)
                                   :type 'gneiss-repl-error)))
          (should (eq (cadr error) 'timeout)))))))

(ert-deftest gneiss-repl-comma-bind-preserves-expression ()
  (let ((session (gneiss-repl--make-session :module "app")) requests)
    (cl-letf (((symbol-function 'gneiss-repl-request-sync)
               (lambda (op fields &optional s)
                 (push (list op fields s) requests)
                 '((value "\"two  spaces\"") (ty "String") (stdout "hello") (stderr "")))))
      (should (equal (gneiss-repl--meta-command session
                       ",bind greeting (str-concat \"two  spaces\"\n  \"!\")")
                     "hello\n=> \"two  spaces\" : String"))
      (should (equal (car requests)
                     `(eval ((module . "app") (expr . "(str-concat \"two  spaces\"\n  \"!\")")
                             (bind-root . "greeting")) ,session))))
    (dolist (input '(",bind" ",bind greeting" ",bind greeting  "))
      (should (string-match-p "Usage: ,bind" (error-message-string
                                              (should-error (gneiss-repl--meta-command session input)
                                                            :type 'user-error)))))))

(ert-deftest gneiss-repl-comma-release-help-module-repair ()
  (let ((session (gneiss-repl--make-session :module "user" :generation 1)) requests repaired)
    (cl-letf (((symbol-function 'gneiss-repl-request-sync)
               (lambda (op fields &optional _s)
                 (push (list op fields) requests)
                 (pcase op
                   ('list-modules '((module (name "user")) (module (name "app"))))
                   ('release-root '((released "world")))
                   ('status '((gen 1) (roots 0) (open-candidates ()))))))
              ((symbol-function 'gneiss-live-show-repair) (lambda () (setq repaired t))))
      (should (string-match-p ",bind <name> <expr>" (gneiss-repl--meta-command session ",help")))
      (should (equal (gneiss-repl--meta-command session ",status")
                     "module user\n((gen 1) (roots 0) (open-candidates nil))"))
      (gneiss-repl--meta-command session ",release world")
      (should (equal (car requests) '(release-root ((root . "world")))))
      (gneiss-repl--meta-command session ",module app")
      (should (equal (gneiss-repl--session-module session) "app"))
      (should (string-match-p "Unknown loaded module: absent"
                             (error-message-string (should-error
                                                    (gneiss-repl--meta-command session ",module absent")
                                                    :type 'user-error))))
      (gneiss-repl--meta-command session ",repair")
      (should repaired)
      (should (string-match-p "Unknown meta-command: absent"
                             (error-message-string (should-error
                                                    (gneiss-repl--meta-command session ",absent")
                                                    :type 'user-error)))))))

(ert-deftest gneiss-repl-comma-load-disk-and-stage ()
  (let* ((root (make-temp-file "gneiss-comma-load-" t))
         (path (expand-file-name "edited.gneiss" root))
         (source "(module app)\n(define answer 42)\n")
         (session (gneiss-repl--make-session :root root :module-list '(("app" . "app.gneiss"))
                                              :module-list-generation 0)) requests)
    (unwind-protect
        (progn
          (write-region source nil path nil 'silent)
          (cl-letf (((symbol-function 'gneiss-repl--publish)
                     (lambda (s op fields) (push (list s op fields) requests) '(published (gen 2))))
                    ((symbol-function 'gneiss-repair--request)
                     (lambda (op fields) (push (list op fields) requests) '(updated (candidate 1) (conditions ())))))
            (gneiss-repl--meta-command session ",load edited.gneiss")
            (should (equal (car requests) `(,session load-module ((path . ,path) (source . ,source)))))
            (setf (gneiss-repl--session-candidate session) 1)
            (gneiss-repl--meta-command session ",load edited.gneiss")
            (should (equal (car requests) `(repair-edit ((edits . (("app" ,source)))))))))
      (delete-directory root t))))

(ert-deftest gneiss-repl-comma-exit-owned-and-tcp ()
  (dolist (owned '(nil t))
    (dolist (command '(",quit" ",shutdown"))
      (let* ((process (make-pipe-process :name "gneiss-comma-exit" :noquery t))
             (session (gneiss-repl--make-session :process process :owned owned))
             (gneiss-repl--session session)
             requests outputs)
        (unwind-protect
            (cl-letf (((symbol-function 'gneiss-repl-request-sync)
                       (lambda (op &optional _fields _s)
                         (push op requests)
                         (when (eq op 'shutdown) (delete-process process))))
                      ((symbol-function 'comint-output-filter)
                       (lambda (_process output) (push output outputs))))
              (process-put process 'gneiss-session session)
              (gneiss-repl--input-sender process command)
              (should-not (process-live-p process))
              (should-not gneiss-repl--session)
              (should-not outputs)
              (should (equal requests (and (or owned (equal command ",shutdown")) '(shutdown)))))
          (when (process-live-p process) (delete-process process)))))))

(ert-deftest gneiss-repl-comma-release-completion-and-candidate-prompt ()
  (let ((session (gneiss-repl--make-session :candidate 9 :generation 3)))
    (should (equal (gneiss-repl--prompt session) "user[g3 c#9]> "))
    (with-temp-buffer
      (insert ",release wo")
      (cl-letf (((symbol-function 'gneiss-repl-request-sync)
                 (lambda (&rest _) '((root (name "world"))))))
        (let ((capf (gneiss-live--repl-meta-capf session (point-min))))
          (should (equal (nth 2 capf) '("world")))
          (should (equal (buffer-substring (car capf) (cadr capf)) "wo")))))))

(ert-deftest gneiss-repl-input-stages-definition-with-open-candidate ()
  (let* ((process (make-pipe-process :name "gneiss-comma-stage" :noquery t))
         (session (gneiss-repl--make-session :process process :module "app" :candidate 4 :generation 2))
         (input "(define answer 42)") staged outputs)
    (unwind-protect
        (cl-letf (((symbol-function 'gneiss-repair--request)
                   (lambda (op fields)
                     (setq staged (list op fields)) '(updated (candidate 4) (conditions ()))))
                  ((symbol-function 'gneiss-repl--publish)
                   (lambda (&rest _) (ert-fail "Open candidate must receive the definition")))
                  ((symbol-function 'comint-output-filter)
                   (lambda (_process output) (push output outputs))))
          (process-put process 'gneiss-session session)
          (gneiss-repl--input-sender process input)
          (should (equal staged `(repair-define-form ((module . "app") (source . ,input)))))
          (should (equal (car outputs) "app[g2 c#4]> ")))
      (delete-process process))))

(ert-deftest gneiss-repl-comma-single-name-arity ()
  (let ((session (gneiss-repl--make-session)))
    (dolist (command '("module" "release" "inspect" "doc"))
      (should (string-match-p
               "requires exactly one argument"
               (error-message-string
                (should-error (gneiss-repl--meta-command session (concat "," command " one two"))
                              :type 'user-error)))))))

(ert-deftest gneiss-repl-comma-load-broken-startup-path-fallback ()
  (let* ((root (make-temp-file "gneiss-comma-broken-" t))
         (path (expand-file-name "broken.gneiss" root))
         (session (gneiss-repl--make-session :root root :candidate 1)) staged)
    (unwind-protect
        (cl-letf (((symbol-function 'gneiss-repl-request-sync)
                   (lambda (op &rest _)
                     (should (eq op 'list-modules))
                     '((module (name "user") (path "user")))))
                  ((symbol-function 'gneiss-repair--request)
                   (lambda (op fields)
                     (setq staged (list op fields)) '(updated (candidate 1) (conditions ())))))
          ;; The startup module never loaded, so retain the original file key.
          ;; Also let the server diagnose a replacement with no module header.
          (dolist (source '("(module app)\n(define answer 42)\n" "(define answer"))
            (write-region source nil path nil 'silent)
            (gneiss-repl--meta-command session ",load broken.gneiss")
            (should (equal staged `(repair-edit ((edits . ((,path ,source)))))))))
      (delete-directory root t))))

(provide 'gneiss-repl-test)
;;; gneiss-repl-test.el ends here
