"""Recompute authored speech teaching examples without downloading or running models."""
from pathlib import Path
import json,math
ROOT=Path(__file__).resolve().parents[1]
OUT=ROOT/"experiments/output/speech-codec"
def reasoning_budget(buffer_s,next_audio_s,scheduling_s,tokens_per_second,cap=100):
    remaining=buffer_s-next_audio_s-scheduling_s
    return {"buffer_s":buffer_s,"next_audio_s":next_audio_s,"scheduling_s":scheduling_s,
            "available_reasoning_s":max(0.,remaining),
            "raw_token_budget":math.floor(max(0.,remaining)*tokens_per_second),
            "chosen_token_budget":min(cap,math.floor(max(0.,remaining)*tokens_per_second)),
            "stall_if_scheduling_cost_is_spent_s":max(0.,-remaining)}
def main():
    logits=[math.log(2),math.log(6),math.log(2)]
    masses=[math.exp(x) for x in logits]
    weights=[x/sum(masses) for x in masses]
    values=[1,3,8]
    datasets=["AddSub","MultiArith","SinglEq","SVAMP","GSM8K"]
    rows={"GLM-4-Voice":[59.42,62.,71.,44.,29.],"No reasoning":[66.06,70.69,77.98,64.43,35.73],"TBS":[79.82,85.63,89.91,75.29,64.94],"STITCH-R":[78.9,88.51,93.58,73.83,58.7],"STITCH-S":[81.65,87.93,91.74,72.15,56.72]}
    paper={"source":"sources/papers/speech-stitch-2507.15375v1.pdf, Table 1a, page 8","metric":"Accuracy of generated response text tokens, not this project's codec output.","datasets":datasets,"rows":{name:{"values":nums,"mean_from_rounded_dataset_cells":sum(nums)/5} for name,nums in rows.items()},"speaking_vs_no_reasoning_percentage_points":78.04-62.98,"speaking_vs_tbs_percentage_points":78.04-79.12,"gsm8k_speaking_vs_tbs_percentage_points":56.72-64.94}
    paper["speech_transcript_table6"]={"source":"sources/papers/speech-stitch-2507.15375v1.pdf, Table 6, page 19","asr":"Whisper-large-v3","stitch_s_dataset_values":[73.39,84.48,81.65,66.78,52.18],"reported_mean_percent":71.70,"difference_from_response_text_percentage_points":78.04-71.70,"path":"Generated speech waveform, then ASR transcription, then answer evaluation."}
    result={"label":"Authored numerical illustrations unless a paper source is named; no speech LLM inference.",
      "attention":{"scaled_logits":logits,"weights":weights,"values":values,"weighted_value":sum(a*v for a,v in zip(weights,values))},
      "two_modes_squared_error":[{"prediction":a,"expected_loss":.5*(a+1)**2+.5*(a-1)**2} for a in [-1,0,1]],
      "next_token_losses":{"probability_0p6":-math.log(.6),"probability_0p1":-math.log(.1)},
      "data_conversion":{"hours":1000000,"text_tokens_per_minute_assumption":100,"implied_text_tokens":1000000*60*100,"years_for_15trillion_at_same_rate":15e12/(100*60*24*365)},
      "taste_position_example":{"positions":6,"rvq_layers":4,"codebook_size":512,"bits_per_index":9,"indices":24,"speech_index_bits":216,"asr_scalar_values":[1,3,5],"word_mean":3,"lm_subword_values":[3,3]},
      "stitch_budget":{"paper_tokens_per_second":80,"playback_seconds":2,"text_tokens":13,"speech_tokens":26,"capacity_for_reasoning_tokens":80*2-13-26,"chosen_reasoning_tokens":100,"main_tokens_for_r_first_chunk":139,"main_tokens_for_s_first_chunk":39,"r_main_token_compute_seconds":139/80,"s_main_token_compute_seconds":39/80,"note":"Paper's simplified main-token count; first playback also involves prefill, control tokens, synthesis and output scheduling."},
      "buffer_examples":[reasoning_budget(2,c,.1,80) for c in [.5,1.4,2.2]],
      "old_buffer_exercise":reasoning_budget(1.8,.6,.2,80),
      "stitch_paper_values":paper,
      "tempo":{"bpm":60,"seconds_between_starts":1,"count_1_to_10_onsets_if_first_is_zero":list(range(10)),"first_to_last_onset_seconds":9}}
    OUT.mkdir(parents=True,exist_ok=True)
    (OUT/"teaching-calculations.json").write_text(json.dumps(result,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    print(json.dumps(result,ensure_ascii=False,indent=2))
if __name__=="__main__":
    main()
