;;; gneiss-mode-test.el --- ERT tests for gneiss-mode -*- lexical-binding: t; -*-

;;; Commentary:
;; Run with:
;;   emacs --batch -L emacs -l ert -l gneiss-mode-test -f ert-run-tests-batch-and-exit

;;; Code:

(require 'ert)
(require 'gneiss-mode)

(defun gneiss-test--indent (input)
  "Indent INPUT in `gneiss-mode' and return the resulting buffer text."
  (with-temp-buffer
    (insert input)
    (gneiss-mode)
    (font-lock-ensure)
    (indent-region (point-min) (point-max))
    (buffer-string)))

(ert-deftest gneiss-mode-auto-mode-alist ()
  (should (eq (cdr (assoc "\\.gneiss\\'" auto-mode-alist)) 'gneiss-mode)))

(ert-deftest gneiss-mode-char-literals-do-not-break-sexps ()
  (with-temp-buffer
    (insert "(define (esc c)\n"
            "  (match c\n"
            "    [#\\\\ \"\\\\\\\\\"]\n"
            "    [#\\\" \"\\\\\\\"\"]\n"
            "    [#\\( \"(\"]\n"
            "    [#\\; \";\"]\n"
            "    [#\\u{28} \"(\"]\n"
            "    [_ \"#\\\\\\\"\"]))\n")
    (gneiss-mode)
    (syntax-propertize (point-max))
    (goto-char (point-min))
    ;; Navigating over the whole top-level form must succeed cleanly.
    (forward-sexp 1)
    (should (= (point) (1- (point-max))))
    ;; End of buffer must be outside strings, comments, and parens.
    (let ((state (syntax-ppss (point-max))))
      (should (= (nth 0 state) 0))
      (should-not (nth 3 state))
      (should-not (nth 4 state)))))

(ert-deftest gneiss-mode-apostrophe-inside-identifier ()
  (with-temp-buffer
    (insert "(define x' 1)")
    (gneiss-mode)
    (goto-char 9)
    (should (equal (thing-at-point 'symbol t) "x'"))))

(ert-deftest gneiss-mode-indent-special-forms ()
  (should
   (equal
    (gneiss-test--indent
     (concat "(define (foo x)\n"
             "(let [a 1\n"
             "b 2]\n"
             "(if (int= a b)\n"
             "(+ a x)\n"
             "(- b x))))\n"))
    (concat "(define (foo x)\n"
            "  (let [a 1\n"
            "        b 2]\n"
            "    (if (int= a b)\n"
            "      (+ a x)\n"
            "      (- b x))))\n"))))

(ert-deftest gneiss-mode-indent-match-and-define-type ()
  (should
   (equal
    (gneiss-test--indent
     (concat "(define-type (Option a)\n"
             "None\n"
             "(Some a))\n\n"
             "(define (unwrap fallback opt)\n"
             "(match opt\n"
             "[None\n"
             "fallback]\n"
             "[(Some v)\n"
             "v]))\n"))
    (concat "(define-type (Option a)\n"
            "  None\n"
            "  (Some a))\n\n"
            "(define (unwrap fallback opt)\n"
            "  (match opt\n"
            "    [None\n"
            "     fallback]\n"
            "    [(Some v)\n"
            "     v]))\n"))))

(ert-deftest gneiss-mode-indent-pipeline-and-applications ()
  (should
   (equal
    (gneiss-test--indent
     (concat "(~> items\n"
             "(map transform)\n"
             "(filter keep?))\n"))
    (concat "(~> items\n"
            "    (map transform)\n"
            "    (filter keep?))\n"))))

(ert-deftest gneiss-mode-font-lock-faces ()
  (with-temp-buffer
    (insert "(module gneiss.demo)\n"
            "(define-type (Option a) None (Some a))\n"
            "(decl add : Int -> Int -> Int)\n"
            "(define (add x y) (+ x 42))\n")
    (gneiss-mode)
    (font-lock-ensure)
    (let ((face-at (lambda (needle)
                     (goto-char (point-min))
                     (search-forward needle)
                     (get-text-property (match-beginning 0) 'face))))
      (should (eq (funcall face-at "module") 'font-lock-keyword-face))
      (should (eq (funcall face-at "gneiss.demo") 'font-lock-constant-face))
      (should (eq (funcall face-at "Option") 'font-lock-type-face))
      (should (eq (funcall face-at "None") 'font-lock-type-face))
      (should (eq (funcall face-at "add") 'font-lock-function-name-face))
      (should (eq (funcall face-at "->") 'font-lock-builtin-face))
      (should (eq (funcall face-at "Int") 'font-lock-type-face))
      (should (eq (funcall face-at "42") gneiss-mode--number-face)))))

(defconst gneiss-test--multiline-form
  (concat "(define text\n"
          "  \"\"\" \t\n"
          "  single \" double \"\" and escaped \\\"\\\"\\\"\n"
          "  ; (define Fake [()]) #\\\"\n"
          "  \"\"\\\" still content\n"
          "  \"\"\") ; outer comment\n")
  "Multiline literal containing syntax significant to Emacs.")

(ert-deftest gneiss-mode-multiline-strings-syntax-and-navigation ()
  (with-temp-buffer
    (insert gneiss-test--multiline-form)
    (gneiss-mode)
    (syntax-propertize (point-max))
    (goto-char (point-min))
    (search-forward "\"\"\"")
    (let ((opening (match-beginning 0)))
      (should (equal (get-text-property opening 'syntax-table)
                     (string-to-syntax "|")))
      (goto-char opening)
      (forward-sexp)
      (should (eq (char-after) ?\)))
      (backward-sexp)
      (should (= (point) opening)))
    (dolist (needle '("single" "double" "escaped" "; (define" "Fake" "still content"))
      (goto-char (point-min))
      (search-forward needle)
      (let ((state (syntax-ppss (match-beginning 0))))
        (should (eq (nth 3 state) t))
        (should-not (nth 4 state))))
    (goto-char (point-min))
    (forward-sexp)
    (should (looking-at " ; outer comment"))
    (search-forward "outer comment")
    (should (nth 4 (syntax-ppss)))
    (let ((state (syntax-ppss (point-max))))
      (should (= (nth 0 state) 0))
      (should-not (nth 3 state))
      (should-not (nth 4 state)))))

(ert-deftest gneiss-mode-multiline-strings-font-lock ()
  (with-temp-buffer
    (insert gneiss-test--multiline-form)
    (gneiss-mode)
    (font-lock-ensure)
    (dolist (needle '("single" "\" double" "\"\" and" "escaped" "; (define" "Fake" "#\\\""))
      (goto-char (point-min))
      (search-forward needle)
      (should (eq (get-text-property (match-beginning 0) 'face)
                  'font-lock-string-face)))
    (search-forward "outer comment")
    (should (eq (get-text-property (match-beginning 0) 'face)
                'font-lock-comment-face))))

(ert-deftest gneiss-mode-multiline-strings-indent ()
  ;; Content and closing indentation are semantic: preserve both verbatim.
  (let ((input (concat "(define (f)\n"
                       "(consume [\n"
                       "\"\"\"\n"
                       "  a \" and \"\" and \\\"\\\"\\\"\n"
                       "  ; ()\n\n"
                       "  \"\"\"]\n"
                       "value))\n"))
        (expected (concat "(define (f)\n"
                          "  (consume [\n"
                          "            \"\"\"\n"
                          "  a \" and \"\" and \\\"\\\"\\\"\n"
                          "  ; ()\n\n"
                          "  \"\"\"]\n"
                          "           value))\n")))
    (should (equal (gneiss-test--indent input) expected))
    (should (equal (gneiss-test--indent expected) expected))))

(ert-deftest gneiss-mode-multiline-strings-do-not-confuse-other-literals ()
  (with-temp-buffer
    (insert "[#\\\" \"\" \"normal \\\"\\\"\\\"\" ; \"\"\"\n"
            " \"\"\"\r\n"
            " content\r\n"
            " \"\"\"]\n")
    (gneiss-mode)
    (syntax-propertize (point-max))
    (goto-char (point-min))
    (search-forward "normal")
    (should (eq (nth 3 (syntax-ppss)) ?\"))
    (search-forward "content")
    (should (eq (nth 3 (syntax-ppss)) t))
    (goto-char (point-min))
    (forward-sexp)
    (should (= (point) (1- (point-max))))))

(ert-deftest gneiss-mode-multiline-strings-repropertize-edits ()
  (with-temp-buffer
    (insert "(define s\n  \"\"\"\n  first\n  \"\"\")\n")
    (gneiss-mode)
    (font-lock-ensure)
    ;; Turn a content line into an earlier closing delimiter.
    (goto-char (point-min))
    (search-forward "first")
    (replace-match "\"\"\"" t t)
    (syntax-propertize (point-max))
    (should-not (nth 3 (syntax-ppss (point))))
    ;; Restore the content and ensure the original closing fence is restored.
    (delete-region (- (point) 3) (point))
    (insert "first")
    (syntax-propertize (point-max))
    (should (eq (nth 3 (syntax-ppss (point))) t))
    (goto-char (point-min))
    (forward-sexp)
    (should (= (point) (1- (point-max))))))

(defconst gneiss-test--dir
  (file-name-directory (or load-file-name buffer-file-name default-directory))
  "Directory containing `gneiss-mode-test.el'.")

(ert-deftest gneiss-mode-parses-all-stdlib-files ()
  (let ((files (cl-loop for root in '("stdlib" "tools" "compiler")
                        append (directory-files-recursively
                                (expand-file-name (concat "../" root) gneiss-test--dir)
                                "\\.gneiss\\'"))))
    (should (= (length files) 39))
    (dolist (file files)
      (with-temp-buffer
        (insert-file-contents file)
        (gneiss-mode)
        (font-lock-ensure)
        (check-parens)))))

(ert-deftest gneiss-mode-project-manifest-priority ()
  (let* ((root (make-temp-file "gneiss-project-" t))
         (nested (expand-file-name "nested/src" root)))
    (unwind-protect
        (progn
          (make-directory nested t)
          (write-region "" nil (expand-file-name "gneiss-project.sexp" root) nil 'silent)
          (write-region "" nil (expand-file-name "nested/Cargo.toml" root) nil 'silent)
          (should (equal (gneiss-mode--project-root (expand-file-name "main.gneiss" nested))
                         (file-name-as-directory root))))
      (delete-directory root t))))

(ert-deftest gneiss-mode-unconnected-load-prompt ()
  (dolist (accept '(nil t))
    (with-temp-buffer
      (gneiss-mode)
      (setq buffer-file-name (expand-file-name "main.gneiss" temporary-file-directory))
      (let ((source (current-buffer)) prompt started loaded)
        (cl-letf (((symbol-function 'y-or-n-p)
                   (lambda (text) (setq prompt text) accept))
                  ((symbol-function 'gneiss-jack-in)
                   (lambda (root &optional _file)
                     (setq started root)
                     (set-buffer (get-buffer-create " *gneiss-test-repl*"))))
                  ((symbol-function 'gneiss-live-load-module)
                   (lambda () (interactive) (setq loaded (current-buffer)))))
          (unwind-protect
              (progn
                (call-interactively (key-binding (kbd "C-c C-k")))
                (should (string-match-p "No live Gneiss REPL for project .*Jack in now?" prompt))
                (if accept
                    (progn (should started) (should (eq loaded source)))
                  (should-not started) (should-not loaded)))
            (when-let* ((buffer (get-buffer " *gneiss-test-repl*")))
              (kill-buffer buffer))))))))

(ert-deftest gneiss-mode-format-uses-first-class-command ()
  (with-temp-buffer
    (gneiss-mode)
    (setq buffer-file-name (expand-file-name "with spaces.gneiss" temporary-file-directory))
    (let ((gneiss-sysroot-dir "/a sysroot") called reverted)
      (cl-letf (((symbol-function 'gneiss-mode--resolve-executable) (lambda () "/bin/gneiss"))
                ((symbol-function 'call-process)
                 (lambda (program _in _out _display &rest args)
                   (setq called (cons program args)) 0))
                ((symbol-function 'revert-buffer) (lambda (&rest _) (setq reverted t)))
                ((symbol-function 'gneiss-live-format-buffer) (lambda () nil)))
        (gneiss-format-buffer)
        (should (equal called (list "/bin/gneiss" "fmt" "--sysroot" "/a sysroot"
                                    "--write" buffer-file-name)))
        (should reverted)))))

(ert-deftest gneiss-mode-sysroot-precedes-legacy-library ()
  (let ((process-environment (copy-sequence process-environment))
        (gneiss-source-roots nil) (gneiss-stdlib-dir nil) (gneiss-sysroot-dir nil))
    (setenv "GNEISS_HOME" temporary-file-directory)
    (setenv "GNEISS_LIB" temporary-file-directory)
    (should-not (gneiss-mode--source-directories temporary-file-directory))
    (setenv "GNEISS_HOME" nil)
    (let ((gneiss-sysroot-dir temporary-file-directory))
      (should-not (gneiss-mode--source-directories temporary-file-directory)))))

(ert-deftest gneiss-mode-format-prefers-live-hook ()
  (with-temp-buffer
    (gneiss-mode)
    (insert "(define   x 1)")
    (let (called)
      (cl-letf (((symbol-function 'gneiss-live-format-buffer)
                 (lambda () (setq called (buffer-string)) t))
                ((symbol-function 'save-buffer)
                 (lambda (&rest _) (ert-fail "Unexpected save")))
                ((symbol-function 'call-process)
                 (lambda (&rest _) (ert-fail "Unexpected CLI"))))
        (gneiss-format-buffer)
        (should (equal called "(define   x 1)"))))))

(ert-deftest gneiss-mode-box1-font-lock ()
  (with-temp-buffer
    (insert "(define-syntax choose (syntax-rules [:else] [(choose x) x]))\n"
            "(cond [:else (when true (unless false (let-ok [] (let-some [] (and* true (or* false))))))])\n"
            "(match x [a :when true a])\n(export [:from m choose])\n")
    (gneiss-mode)
    (font-lock-ensure)
    (dolist (word '("define-syntax" "syntax-rules" "cond" "when" "unless"
                    "let-ok" "let-some" "and*" "or*"))
      (goto-char (point-min))
      (search-forward (concat "(" word))
      (should (eq (get-text-property (1+ (match-beginning 0)) 'face)
                  'font-lock-keyword-face)))
    (dolist (word '(":else" ":when" ":from"))
      (goto-char (point-min))
      (search-forward word)
      (should (eq (get-text-property (match-beginning 0) 'face)
                  'font-lock-builtin-face)))
    (goto-char (point-min))
    (search-forward "choose")
    (should (eq (get-text-property (match-beginning 0) 'face)
                'font-lock-function-name-face))))

(ert-deftest gneiss-mode-box1-indentation ()
  (let ((expected
         (concat "(define-syntax choose\n"
                 "  (syntax-rules [:else]\n"
                 "    [(choose x)\n"
                 "     x]))\n"
                 "(cond\n"
                 "  [true\n"
                 "   (when true\n"
                 "     (unless false\n"
                 "       (let-ok [x (Ok 1)]\n"
                 "         (let-some [y (Some x)]\n"
                 "           (and* true\n"
                 "             (or* false\n"
                 "               true))))))]\n"
                 "  [:else ()])\n"
                 "(match x\n"
                 "  [(or (Some x) (Some x)) :when true\n"
                 "   x]\n"
                 "  [_ 0])\n"
                 "(export [:from m\n"
                 "         choose])\n")))
    (should (equal (gneiss-test--indent
                    (replace-regexp-in-string "^ +" "" expected))
                   expected))
    (should (equal (gneiss-test--indent expected) expected))))

(provide 'gneiss-mode-test)
;;; gneiss-mode-test.el ends here
