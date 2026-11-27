"""Local web server. Measurements are processed in memory only."""
import argparse
import json
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import joblib
import pandas as pd
import sklearn
from features import RAW, transform
ROOT = Path(__file__).resolve().parent


def predict(bundle, values):
    if not isinstance(values, dict) or set(values) != set(RAW) or any(isinstance(v, bool) for v in values.values()):
        raise ValueError('Expected exactly five numeric measurements.')
    row = transform(pd.DataFrame([{k: float(values[k]) for k in RAW}]))
    features = {k: float(v) for k, v in row.iloc[0].items()}
    return {'demo': bundle['report']['demo'], 'features': features,
            'selected_model': bundle['report']['selected_model'],
            'predictions': {name: {'class': 'Identical (MZ)' if m.predict(row)[0] else 'Fraternal (DZ)',
                                   'mz_score': float(m.predict_proba(row)[0, list(m.classes_).index(1)])}
                            for name, m in bundle['models'].items()}}


def make_handler(bundle):
    class Handler(BaseHTTPRequestHandler):
        def respond(self, body, status=200, kind='application/json'):
            data = body if isinstance(body, bytes) else json.dumps(body, allow_nan=False).encode()
            self.send_response(status)
            self.send_header('Content-Type', kind+'; charset=utf-8')
            self.send_header('Content-Length', str(len(data)))
            self.send_header('Cache-Control', 'no-store')
            self.send_header('X-Content-Type-Options', 'nosniff')
            self.send_header('X-Frame-Options', 'DENY')
            self.end_headers()
            self.wfile.write(data)

        def do_GET(self):
            if self.path == '/': self.respond((ROOT/'index.html').read_bytes(), kind='text/html')
            elif self.path == '/metrics': self.respond(bundle['report'])
            elif self.path == '/health': self.respond({'status': 'ok', 'mode': 'demo' if bundle['report']['demo'] else 'real'})
            else: self.respond({'error': 'Not found'}, 404)

        def do_POST(self):
            if self.path != '/predict': return self.respond({'error': 'Not found'}, 404)
            try:
                if self.headers.get('Content-Type','').split(';')[0] != 'application/json':
                    return self.respond({'error':'Use application/json'}, 415)
                n = int(self.headers.get('Content-Length', '0'))
                if not 0 < n <= 8192: raise ValueError('Invalid request size')
                values = json.loads(self.rfile.read(n))
                self.respond(predict(bundle, values))
            except (ValueError, TypeError, KeyError, OverflowError):
                self.respond({'error': 'Invalid measurements. Enter age 18–100, height 1.1–2.3 m, weight 25–250 kg.'}, 400)
    return Handler


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--demo', action='store_true', help='Train and run synthetic software demo')
    p.add_argument('--port', type=int, default=8000)
    args = p.parse_args()
    mode = 'demo' if args.demo else 'real'
    path = ROOT/'models'/mode/'twins.joblib'
    if args.demo:
        from demo import fixture
        from train import fit
        csv = ROOT/'data'/'synthetic_demo.csv'
        fixture().to_csv(csv, index=False)
        fit(csv, path.parent, demo=True)
    if not path.exists():
        p.error('No real model. Run setup_data.py --confirm-terms or app.py --demo for software testing.')
    bundle = joblib.load(path)  # Only load locally generated, trusted artifacts.
    if bundle['report']['sklearn_version'] != sklearn.__version__:
        p.error('Model version differs from installed scikit-learn; retrain the model.')
    print(f'Open http://127.0.0.1:{args.port} ({mode} mode)', flush=True)
    ThreadingHTTPServer(('127.0.0.1', args.port), make_handler(bundle)).serve_forever()

if __name__ == '__main__': main()
