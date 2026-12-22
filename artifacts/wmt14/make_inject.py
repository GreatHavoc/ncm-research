import json
ratings = json.load(open('ratings.json', encoding='utf-8'))
payload = json.dumps(ratings, ensure_ascii=False)
lines = []
lines.append('var __injectedLabels = ' + payload + ';')
lines.append('localStorage.setItem("ncm-blinded-wmt14-review-v1", JSON.stringify(__injectedLabels));')
lines.append('localStorage.setItem("ncm-blinded-wmt14-review-v1-reviewer", "agent");')
lines.append('console.log("injected", Object.keys(__injectedLabels).length);')
open('inject.js', 'w', encoding='utf-8').write('\n'.join(lines))
print('ok')