"""Rend un fichier pptxgenjs lisible par PowerPoint 2007.

PowerPoint 2007 refuse trois écarts au schéma que les versions récentes tolèrent :
1. un <a:pPr> répété après chaque run d'un même paragraphe (la diapositive s'affiche vide) ;
2. <p:notesMasterIdLst> placé après <p:sldIdLst> (le fichier ne s'ouvre pas) ;
3. le masque de notes de pptxgenjs, qui partage le thème des diapositives.
Le script corrige les deux premiers et remplace le masque de notes par celui d'un fichier natif (avec son thème).

Usage : python tools/slides/compat2007.py entree.pptx tools/slides/notes_master_2007.pptx sortie.pptx
"""
import re
import sys
import zipfile

MID_PPR = re.compile(r"(</a:r>)(?:<a:pPr\b[^>]*/>|<a:pPr\b[^>]*>.*?</a:pPr>)")
THEME_CT = "application/vnd.openxmlformats-officedocument.theme+xml"


def strip_mid_ppr(xml: str) -> str:
    """Supprime les <a:pPr> qui suivent un run : seul le premier élément d'un paragraphe peut être un pPr."""
    out = MID_PPR.sub(r"\1", xml)
    while out != xml:
        xml, out = out, MID_PPR.sub(r"\1", out)
    return out


def main(src: str, native: str, dst: str) -> None:
    z, zn = zipfile.ZipFile(src), zipfile.ZipFile(native)
    parts = {n: z.read(n) for n in z.namelist() if not n.endswith("/")}  # sans entrées de dossier
    for name in ("ppt/notesMasters/notesMaster1.xml", "ppt/notesMasters/_rels/notesMaster1.xml.rels",
                 "ppt/theme/theme2.xml"):
        parts[name] = zn.read(name)
    for name in [n for n in parts if n.startswith("ppt/slides/slide") and n.endswith(".xml")]:
        parts[name] = strip_mid_ppr(parts[name].decode("utf-8")).encode("utf-8")

    pres = parts["ppt/presentation.xml"].decode("utf-8")
    m = re.search(r"<p:notesMasterIdLst>.*?</p:notesMasterIdLst>", pres)
    if m:  # ordre du schéma : sldMasterIdLst, notesMasterIdLst, sldIdLst
        pres = pres.replace(m.group(0), "").replace("<p:sldIdLst>", m.group(0) + "<p:sldIdLst>", 1)
    parts["ppt/presentation.xml"] = pres.encode("utf-8")

    ct = parts["[Content_Types].xml"].decode("utf-8")
    if "/ppt/theme/theme2.xml" not in ct:
        ct = ct.replace("</Types>", f'<Override PartName="/ppt/theme/theme2.xml" ContentType="{THEME_CT}"/></Types>')
    parts["[Content_Types].xml"] = ct.encode("utf-8")

    with zipfile.ZipFile(dst, "w", zipfile.ZIP_DEFLATED) as out:
        for name in ["[Content_Types].xml"] + [n for n in parts if n != "[Content_Types].xml"]:
            out.writestr(name, parts[name])
    print("écrit :", dst)


if __name__ == "__main__":
    main(*sys.argv[1:4])
