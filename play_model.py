"""Play one local, decision-by-decision match against a saved PPO policy."""
import argparse
from pathlib import Path

import numpy as np

from native_visualizer import CARD_NAMES
from policy_inspection import checkpoint_config, load_policy
from training_runtime import load_object


def play(env):
    observation = env.reset()
    print("你在下方。棋盘上 + 是己方，- 是敌方，* 是双方重叠。")
    while True:
        own, enemy = observation["spatial"][0, :2]
        height, width = own.shape
        board = np.asarray(list(".+-*"))[own.astype(int) + 2 * enemy.astype(int)]
        for y in reversed(range(height)):
            print(f"{y:2} {''.join(board[y])}")
        print("   " + "".join(str(x % 10) for x in range(width)) + "  x")
        state = env.env_method("get_state")[0]
        hand = observation["hand"][0]
        cards = "  ".join(f"{i} {CARD_NAMES[token]}({card.cost}费)"
                          for i, (token, card) in enumerate(zip(hand, state.players[0].hand), 1))
        print(f"tick {state.tick}  皇冠 {state.crowns[0]}–{state.crowns[1]}  "
              f"圣水 {state.players[0].elixir / 10000:.1f}  {cards}")
        mask = observation["action_mask"][0]
        while True:
            entry = input("输入 手牌号 x y，回车等待，q 退出 > ").strip()
            if entry.lower() == "q":
                return
            if not entry:
                action = (0, 0, 0)
                break
            try:
                slot, x, y = map(int, entry.split())
            except ValueError:
                print("请输入三个整数，例如 1 8 10。")
                continue
            if 1 <= slot <= 4 and 0 <= x < width and 0 <= y < height and mask[slot, y, x]:
                action = (slot, y, x)
                break
            print("当前无法这样出牌，请检查圣水、手牌号和落点。")
        observation, _, dones, infos = env.step(np.asarray([action], dtype=np.int64))
        info = infos[0]
        if action[0] and not info["deployment_succeeded"]:
            print("引擎未接受这次出牌。")
        if dones[0]:
            result = {0: "你赢了", 1: "模型获胜"}.get(info["winner"], "平局")
            print(f"{result}，皇冠 {info['learner_crowns']}–{info['opponent_crowns']}")
            return


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", required=True, type=Path)
    parser.add_argument("--config", type=Path)
    parser.add_argument("--port", type=int)
    args = parser.parse_args()
    if not args.checkpoint.is_file():
        parser.error(f"找不到模型文件 {args.checkpoint}")
    config = checkpoint_config(args.checkpoint, args.config)
    model = load_policy(args.checkpoint, config, device="cpu")
    kwargs = dict(config.get("environment_kwargs", {}))
    kwargs.update(battles=1, learner_roles="p0", opponent_policy=model,
                  port=args.port or config["port"], decision_ticks=config["decision_ticks"])
    env = load_object(config["environment"])(**kwargs)
    try:
        play(env)
    except (EOFError, KeyboardInterrupt):
        print("\n已退出对局。")
    finally:
        env.close()


if __name__ == "__main__":
    main()
