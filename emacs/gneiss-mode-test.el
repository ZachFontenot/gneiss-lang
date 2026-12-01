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
  (let* ((stdlib-dir (expand-file-name "../lib/gneiss" gneiss-test--dir))
         (files (directory-files stdlib-dir t "\\.gneiss\\'")))
    (should (>= (length files) 7))
    (dolist (file files)
      (with-temp-buffer
        (insert-file-contents file)
        (gneiss-mode)
        (font-lock-ensure)
        (check-parens)))))

(provide 'gneiss-mode-test)
;;; gneiss-mode-test.el ends here
