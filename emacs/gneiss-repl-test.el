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

(defun gneiss-repl-test--cleanup ()
  "Close the test session and its presentation buffers."
  (ignore-errors (gneiss-disconnect))
  (dolist (name '("*gneiss-repl*" "*gneiss-doc*" "*gneiss-inspect*"
                  "*gneiss-repair*"))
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
  (should-not (gneiss-repl--top-level-form-p "(+ 1 2)"))
  (should-not (gneiss-repl--top-level-form-p "(let [x 1] x)")))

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
         buffer process)
    (unwind-protect
        (progn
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
          (should (equal (gneiss-repl-test--eval "(repl-inc 41)") "42"))
          (let ((result (gneiss-repl-request-sync
                         'eval '((module . "app")
                                 (expr . "(let [] (io-println \"hello\") (io-eprintln \"warning\") 7)")))))
            (should (equal (gneiss-repl-test--field 'value result) "7"))
            (should (equal (gneiss-repl-test--field 'ty result) "Int"))
            (should (equal (gneiss-repl-test--field 'stdout result) "hello\n"))
            (should (equal (gneiss-repl-test--field 'stderr result) "warning\n")))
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
            (should (string-match-p "app.use" (buffer-string))))
          (should (equal (gneiss-repl-test--eval "(use 123)") "126"))
          (with-current-buffer "*gneiss-repair*"
            (let ((inhibit-read-only t)) (erase-buffer) (insert "stale rendering")))
          (let ((error (should-error (gneiss-repair-retry) :type 'gneiss-repl-error)))
            (should (eq (cadr error) 'conditions-remain))
            (should (gneiss-repl-test--field 'conditions (nthcdr 3 error))))
          (with-current-buffer "*gneiss-repair*"
            (should-not (string-match-p "stale rendering" (buffer-string)))
            (should (string-match-p "app.use" (buffer-string))))
          (with-current-buffer buffer
            (goto-char (point-min))
            (search-forward "(define (use x) (+ (bump x) 1))")
            (replace-match "(define (use x) (str-byte-len (bump x)))" t t)
            (backward-char 2)
            (gneiss-live-repair-define-form))
          (with-current-buffer "*gneiss-repair*"
            (should (string-match-p "READY TO COMMIT" (buffer-string))))
          ;; A separate publication makes the candidate stale; rebase is an
          ;; explicit action and must preserve the staged repaired caller.
          (gneiss-repl-request-sync 'define-form
                                   '((module . "app") (source . "(define sibling 99)")))
          (let ((error (should-error (gneiss-repair-retry) :type 'gneiss-repl-error)))
            (should (eq (cadr error) 'stale-generation))
            (should (< (gneiss-repl-test--field 'expected-gen (nthcdr 3 error))
                       (gneiss-repl-test--field 'gen (nthcdr 3 error)))))
          (gneiss-repair-rebase)
          (gneiss-repair-retry)
          (should (equal (gneiss-repl-test--eval "sibling") "99"))
          (should (equal (gneiss-repl-test--eval "(use 123)") "3"))
          (should (equal (gneiss-repl-test--eval "(call 123)" "consumer") "\"123\""))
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
      (when (buffer-live-p buffer)
        (with-current-buffer buffer (set-buffer-modified-p nil))
        (kill-buffer buffer))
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
  (gneiss-repair-replace-root "replace-me" "(Box 42 \"updated\")" "app")
  (gneiss-repair-release-root "release-me")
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
      (if (eq expected 'shelved)
          (should (equal (gneiss-repl--session-candidate gneiss-repl--session) candidate))
        (should-not (gneiss-repl--session-candidate gneiss-repl--session)))
      (let ((status (gneiss-repl-request-sync 'candidate-status `((candidate . ,candidate)))))
        (should (eq (gneiss-repl-test--field 'status status) expected)))
      (with-current-buffer "*gneiss-repair*"
        (should (string-match-p (symbol-name expected) (buffer-string)))))))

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
            (gneiss-disconnect)
            (should-not (process-live-p stream))
            ;; Disconnecting a borrowed stream leaves its listener available.
            (should (process-live-p listener))
            (gneiss-connect "127.0.0.1" port directory)
            (gneiss-repl-request-sync 'shutdown)
            (gneiss-repl-test--wait (lambda () (not (process-live-p listener))) listener)
            (should (= (process-exit-status listener) 0))))
      (gneiss-repl-test--cleanup)
      (when (and listener (process-live-p listener)) (delete-process listener))
      (when (buffer-live-p output) (kill-buffer output))
      (delete-directory directory t))))

(provide 'gneiss-repl-test)
;;; gneiss-repl-test.el ends here
