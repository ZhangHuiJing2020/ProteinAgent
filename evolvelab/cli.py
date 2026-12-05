import argparse
import json
import os
from .data import prepare
from .experiment import train_baselines, run_experiments

def main():
    parser = argparse.ArgumentParser(description='GB1 directed evolution workbench')
    parser.add_argument('command',choices=['prepare','train','experiment','analyze','report','all','serve'])
    parser.add_argument('--seeds',default='11,29,47')
    parser.add_argument('--rounds',type=int,default=3)
    parser.add_argument('--k',type=int,default=10)
    parser.add_argument('--port',type=int,default=int(os.getenv('PORT','8000')))
    parser.add_argument('--host',default=os.getenv('HOST','127.0.0.1'),help='127.0.0.1 for local access; 0.0.0.0 for LAN/container access.')
    parser.add_argument('--llm',action='store_true',help='Run actual API-backed Agent policies; save separate llm_* artifacts.')
    args = parser.parse_args()
    if args.llm and args.command != 'experiment':
        parser.error('--llm 只适用于 experiment；真实 LLM 结果不覆盖默认报告。')
    if args.command in ('prepare','all'):
        print(json.dumps(prepare(),ensure_ascii=False,indent=2),flush=True)
    if args.command in ('train','all'):
        print(json.dumps(train_baselines(),ensure_ascii=False,indent=2),flush=True)
    if args.command in ('experiment','all'):
        run_experiments(tuple(int(s) for s in args.seeds.split(',')),args.rounds,args.k,use_llm=args.llm)
    if args.command == 'analyze':
        from .analysis import analyze_saved
        result=analyze_saved()
        print(json.dumps(result,ensure_ascii=False,indent=2))
    if args.command in ('report','all'):
        from .report import build_report
        build_report()
    if args.command == 'serve':
        from .access import validate_access_config
        validate_access_config()
        import uvicorn
        uvicorn.run('evolvelab.api:app',host=args.host,port=args.port,workers=1)

if __name__ == '__main__':
    main()
