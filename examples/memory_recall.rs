use nerva::experiment::memory_recall::{
    RECALL_SAMPLES_PER_SPLIT, RECALL_STATE_FLOATS, run_memory_recall,
};

fn main() -> Result<(), Box<dyn std::error::Error>> {
    println!(
        "seed,memory,age,state_floats,samples_per_split,l2,validation_log_loss,validation_accuracy,test_log_loss,test_accuracy"
    );
    for seed in [7, 29, 71, 113, 227] {
        for row in run_memory_recall(seed)? {
            println!(
                "{seed},{:?},{},{RECALL_STATE_FLOATS},{RECALL_SAMPLES_PER_SPLIT},{},{:.6},{:.6},{:.6},{:.6}",
                row.memory,
                row.age,
                row.selected_l2,
                row.validation.log_loss,
                row.validation.accuracy,
                row.test.log_loss,
                row.test.accuracy
            );
        }
    }
    Ok(())
}
