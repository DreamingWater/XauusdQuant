import argparse,json
from .data import Catalog
from .models import REGISTRY

def main():
    parser=argparse.ArgumentParser(description='Offline XAUUSD framework checks only')
    parser.add_argument('action',choices=['audit','models'])
    args=parser.parse_args()
    report=Catalog().audit() if args.action=='audit' else sorted(REGISTRY)
    print(json.dumps(report,indent=2))

if __name__=='__main__':main()

