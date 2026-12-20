"""Clues whose answer is one of a fixed set: seeded into the clue memory, so even a variant
never seen in a solved puzzle is a candidate. Spellings as they sit in the grid (no geresh, no
final letters); where newspapers spell a name two ways, both are listed and the crossings pick.
"""

ENGLISH_LETTERS = [
	"אי", "בי", "סי", "די", "אפ", "גי", "איצ", "אייצ", "איי", "גיי", "קי", "קיי", "אל", "אמ",
	"אנ", "או", "פי", "קיו", "אר", "אס", "טי", "יו", "וי", "דבליו", "אקס", "וואי", "ואי", "זד", "זי",
]
GREEK_LETTERS = [
	"אלפא", "בטא", "גמא", "דלתא", "אפסילונ", "זטא", "אטא", "תטא", "יוטא", "קפא", "למדא", "מי",
	"מו", "ני", "נו", "קסי", "אומיקרונ", "פי", "רו", "סיגמא", "טאו", "יפסילונ", "כי", "חי", "פסי",
	"אומגה",
]
MUSICAL_NOTES = ["דו", "רה", "מי", "פה", "סול", "לה", "סי"]
HEBREW_LETTER_NAMES = [
	"אלפ", "בית", "גימל", "דלת", "הא", "הי", "וו", "זינ", "חית", "טית", "יוד", "כפ", "למד",
	"ממ", "נונ", "סמכ", "עינ", "פא", "פה", "צדי", "קופ", "ריש", "שינ", "תו",
]

FAMILIES = {
	"אות באלפבית האנגלי": ENGLISH_LETTERS,
	"אות באנגלית": ENGLISH_LETTERS,
	"אות לועזית": ENGLISH_LETTERS,
	"אות יוונית": GREEK_LETTERS,
	"אות באלפבית היווני": GREEK_LETTERS,
	"תו מוזיקלי": MUSICAL_NOTES,
	"תו נגינה": MUSICAL_NOTES,
	"צליל": MUSICAL_NOTES,
	"אות עברית": HEBREW_LETTER_NAMES,
	"אות באלפבית העברי": HEBREW_LETTER_NAMES,
}
