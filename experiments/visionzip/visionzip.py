import torch


def select_dominant_tokens(tokens, attention, keep_tokens=96):
    """
    Attention을 많이 받은 이미지 토큰을 선택한다.

    입력:
        tokens:    [B, N, D]    최종 이미지 토큰
        attention: [B, H, N, N]
        keep_tokens: 남길 토큰 개수

    반환:
        selected:  [B, keep_tokens, D]
        indices:   [B, keep_tokens] 원래 토큰 위치
        scores:    [B, N]           전체 토큰의 중요도
    """
    if tokens.ndim != 3 or attention.ndim != 4:
        raise ValueError("tokens는 3차원, attention은 4차원이어야 해.")

    batch, num_tokens, dim = tokens.shape

    if (
        attention.shape[0] != batch
        or attention.shape[1] < 1
        or attention.shape[2:] != (num_tokens, num_tokens)
    ):
        raise ValueError("토큰과 Attention의 크기가 맞지 않아.")

    if tokens.device != attention.device:
        raise ValueError("토큰과 Attention은 같은 장치에 있어야 해.")

    if not 1 <= keep_tokens <= num_tokens:
        raise ValueError("남길 토큰 수는 1 이상 전체 토큰 수 이하여야 해.")

    # 1. 여러 Attention Head의 판단을 평균
    # [B, H, N, N] → [B, N, N]
    mean_attention = attention.float().mean(dim=1)

    # 2. 각 토큰이 다른 토큰들로부터 받은 Attention을 평균
    # [B, 질문하는 토큰, 참고받는 토큰] → [B, 참고받는 토큰]
    scores = mean_attention.mean(dim=1)

    # 3. 점수가 높은 토큰의 위치 선택
    indices = scores.topk(keep_tokens, dim=-1).indices

    # 선택된 토큰은 원래 이미지의 토큰 순서로 배치
    indices = indices.sort(dim=-1).values

    # 4. 선택된 위치에 해당하는 실제 벡터 가져오기
    gather_indices = indices.unsqueeze(-1).expand(-1, -1, dim)
    selected = tokens.gather(dim=1, index=gather_indices)

    return selected, indices, scores

def compress_tokens(
    tokens,
    attention,
    key,
    dominant_count=96,
    contextual_count=32,
):
    """
    중요한 토큰은 보존하고 나머지는 유사도에 따라 병합한다.

    입력:
        tokens:    [B, N, D]
        attention: [B, H, N, N]
        key:       [B, H, N, head_dim]

    반환:
        compressed: [B, dominant_count + contextual_count, D]
        details: 선택 위치, 대표 위치, 그룹별 토큰 개수
    """
    dominant, dominant_indices, _ = select_dominant_tokens(
        tokens, attention, keep_tokens=dominant_count
    )

    batch, num_tokens, dim = tokens.shape
    remaining_count = num_tokens - dominant_count

    if key.ndim != 4:
        raise ValueError("Key는 [B, H, N, head_dim] 형태여야 해.")

    if (
        key.shape[:3] != attention.shape[:3]
        or key.shape[-1] < 1
        or key.device != tokens.device
    ):
        raise ValueError("Key의 크기나 장치가 맞지 않아.")

    if not 1 <= contextual_count <= remaining_count:
        raise ValueError("대표 수는 1 이상, 남은 토큰 수 이하여야 해.")

    # 1. 중요한 토큰을 제외한 나머지 위치 추출
    remaining_mask = torch.ones(
        batch, num_tokens,
        dtype=torch.bool,
        device=tokens.device,
    )
    remaining_mask.scatter_(1, dominant_indices, False)

    all_indices = torch.arange(
        num_tokens, device=tokens.device
    ).expand(batch, -1)

    remaining_indices = all_indices[remaining_mask].reshape(
        batch, remaining_count
    )

    remaining_tokens = tokens.gather(
        1,
        remaining_indices.unsqueeze(-1).expand(-1, -1, dim),
    )

    # 2. Head별 Key를 평균하고 남은 토큰의 Key만 추출
    mean_key = key.float().mean(dim=1)

    remaining_keys = mean_key.gather(
        1,
        remaining_indices.unsqueeze(-1).expand(
            -1, -1, mean_key.shape[-1]
        ),
    )
    remaining_keys = torch.nn.functional.normalize(
        remaining_keys, dim=-1
    )

    # 3. 남은 토큰의 원래 순서에서 대표 위치를 균등 선택
    target_positions = (
        torch.arange(contextual_count, device=tokens.device)
        * remaining_count
        // contextual_count
    )

    is_target = torch.zeros(
        remaining_count, dtype=torch.bool, device=tokens.device
    )
    is_target[target_positions] = True

    merge_positions = torch.arange(
        remaining_count, device=tokens.device
    )[~is_target]

    target_keys = remaining_keys[:, target_positions]
    merge_keys = remaining_keys[:, merge_positions]

    # 4. 대표가 아닌 토큰을 가장 비슷한 대표에 배정
    similarity = merge_keys @ target_keys.transpose(-2, -1)
    assignments = similarity.argmax(dim=-1)

    # 대표 토큰부터 그룹 합계에 넣음
    group_sums = remaining_tokens[:, target_positions].float().clone()
    group_sizes = torch.ones(
        batch, contextual_count,
        dtype=torch.float32,
        device=tokens.device,
    )

    # 배정된 토큰의 벡터와 개수 누적
    group_sums.scatter_add_(
        1,
        assignments.unsqueeze(-1).expand(-1, -1, dim),
        remaining_tokens[:, merge_positions].float(),
    )
    group_sizes.scatter_add_(
        1,
        assignments,
        torch.ones_like(assignments, dtype=torch.float32),
    )

    # 5. 각 그룹의 평균을 contextual token으로 사용
    contextual = (
        group_sums / group_sizes.unsqueeze(-1)
    ).to(tokens.dtype)

    compressed = torch.cat([dominant, contextual], dim=1)

    details = {
        "dominant_indices": dominant_indices,
        "contextual_indices": remaining_indices[:, target_positions],
        "group_sizes": group_sizes,
    }

    return compressed, details

def main():
    # 실제 가중치 없이 선택 함수의 동작부터 확인하는 작은 예제
    tokens = torch.tensor([
        [
            [10.0, 11.0],  # 0번 토큰
            [20.0, 21.0],  # 1번 토큰
            [30.0, 31.0],  # 2번 토큰
            [40.0, 41.0],  # 3번 토큰
        ]
    ])

    # 모든 토큰이 1번과 3번 토큰을 많이 참고하는 예제
    attention = torch.tensor([
        [
            [
                [0.1, 0.4, 0.2, 0.3],
                [0.1, 0.4, 0.2, 0.3],
                [0.1, 0.4, 0.2, 0.3],
                [0.1, 0.4, 0.2, 0.3],
            ]
        ]
    ])

    selected, indices, scores = select_dominant_tokens(
        tokens, attention, keep_tokens=2
    )

    assert indices.tolist() == [[1, 3]]
    assert torch.equal(selected, tokens[:, [1, 3], :])

    print("선택된 위치:", indices.tolist())
    print("선택된 토큰:", selected.tolist())
    print("선택 기능 검사: 통과")


if __name__ == "__main__":
    main()