# Support de soutenance

`reports/final/SOUTENANCE.pptx` (19 diapositives, notes de l'orateur incluses) est généré par
`build_slides.js` (pptxgenjs), puis rendu compatible avec PowerPoint 2007 par `compat2007.py`.
On peut aussi le modifier directement dans PowerPoint.

Régénération (Node.js, depuis la racine du dépôt) :

    npm install pptxgenjs react react-dom react-icons sharp
    set PPTX_SKILL=<dossier contenant scripts/apply_theme.js>
    set REPO=%CD%
    node tools/slides/build_slides.js soutenance_brut.pptx
    python tools/slides/compat2007.py soutenance_brut.pptx tools/slides/notes_master_2007.pptx reports/final/SOUTENANCE.pptx

`apply_theme.js` (écriture des couleurs du thème) vient de l'outil de génération utilisé ; sans lui, retirer
l'appel `applyTheme` : les couleurs du thème Office par défaut s'appliquent alors aux éléments en couleurs de thème.

`notes_master_2007.pptx` est un fichier vide enregistré par PowerPoint 2007, dont on reprend le masque de notes.
