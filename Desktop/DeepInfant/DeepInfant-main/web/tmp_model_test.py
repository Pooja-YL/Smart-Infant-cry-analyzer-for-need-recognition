import os, traceback, sys

# Ensure project root is on sys.path so `predict` can be imported when running from web/ folder
root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, root)

print('CWD:', os.getcwd())
print('PROJECT ROOT:', root)
print('deepinfant.pth exists:', os.path.exists(os.path.join(root, 'deepinfant.pth')))

try:
    from predict import InfantCryPredictor
    print('Creating InfantCryPredictor...')
    p = InfantCryPredictor(model_path='deepinfant.pth')
    print('Model loaded. Device:', p.device)
    # print a small summary of model parameters
    try:
        total = sum(p.numel() for p in p.model.parameters())
        print('Model parameters:', total)
    except Exception:
        pass
except Exception:
    traceback.print_exc()

print('Done')
